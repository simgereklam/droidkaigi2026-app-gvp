package com.m15.gvp.llm

import android.content.Context
import android.util.Log
import com.google.mediapipe.tasks.genai.llminference.LlmInference
import com.google.mediapipe.tasks.genai.llminference.LlmInferenceSession
import com.google.mediapipe.tasks.genai.llminference.ProgressListener
import com.m15.gvp.util.LlmStop
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.util.concurrent.Executor
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

class MediaPipeLlmEngine(context: Context) : LlmClient {

    private val TAG = "GVP.LLM"
    private val appContext = context.applicationContext
    private val generationMutex = Mutex()
    private val requestId = AtomicLong(0)

    @Volatile
    private var llmInference: LlmInference? = null

    @Volatile
    private var spec: LlmModelSpec = GvpLlmModel.DEFAULT

    @Volatile
    var detail: String? = null
        private set

    fun isModelDownloaded(model: LlmModelSpec): Boolean =
        model.isDownloaded(appContext)

    fun initialize(model: LlmModelSpec): Boolean {
        if (!generationMutex.tryLock()) {
            detail = "Previous generation is finishing"
            return false
        }

        try {
            val modelFile = model.resolve(appContext)

            if (modelFile == null) {
                detail = "${model.displayName} not downloaded"
                return false
            }

            llmInference?.close()
            llmInference = null
            spec = model

            val options = LlmInference.LlmInferenceOptions.builder()
                .setModelPath(modelFile.absolutePath)
                .setMaxTokens(model.maxTokens)
                .setPreferredBackend(model.backend)
                .build()

            llmInference = LlmInference.createFromOptions(
                appContext,
                options
            )

            detail = "MediaPipe: ${model.displayName} (${model.backend})"

            Log.i(TAG, "MediaPipe ready: ${model.displayName}")
            return true

        } catch (t: Throwable) {
            Log.e(TAG, "MediaPipe initialization failed", t)
            detail = "MediaPipe load failed: ${t.message}"
            return false
        } finally {
            generationMutex.unlock()
        }
    }

    private fun newSessionOptions():
        LlmInferenceSession.LlmInferenceSessionOptions =
        LlmInferenceSession.LlmInferenceSessionOptions.builder()
            .setTemperature(spec.temperature)
            .setTopK(spec.topK)
            .setTopP(spec.topP)
            .build()

    override fun sendUserText(
        text: String,
        history: List<Pair<String, String>>,
        systemMessage: String
    ): Flow<LlmClient.Event> = channelFlow {

        val myRequest = requestId.incrementAndGet()

        generationMutex.withLock {

            if (requestId.get() != myRequest) {
                return@withLock
            }

            val inference = llmInference

            if (inference == null) {
                trySend(
                    LlmClient.Event.Error(
                        IllegalStateException(
                            "MediaPipe model not initialized"
                        )
                    )
                )
                return@withLock
            }

            val completion = CompletableDeferred<Unit>()
            val markerFound = AtomicBoolean(false)
            val buffer = StringBuilder()

            var emitted = 0
            var session: LlmInferenceSession? = null
            var generationStarted = false

            fun emitText(finalChunk: Boolean) {
                synchronized(buffer) {
                    if (requestId.get() != myRequest) return

                    val cleaned = LlmStop.clean(buffer.toString())
                    val cleanText = cleaned.text

                    if (cleaned.markerHit) {
                        markerFound.set(true)
                    }

                    val safeEnd = if (
                        finalChunk || markerFound.get()
                    ) {
                        cleanText.length
                    } else {
                        (cleanText.length - LlmStop.MAX_MARKER_LEN)
                            .coerceAtLeast(emitted)
                    }

                    if (
                        safeEnd > emitted &&
                        safeEnd <= cleanText.length
                    ) {
                        trySend(
                            LlmClient.Event.TextDelta(
                                cleanText.substring(emitted, safeEnd)
                            )
                        )
                        emitted = safeEnd
                    }
                }
            }

            try {
                val prompt = PromptBuilder.build(
                    text,
                    history,
                    systemMessage,
                    spec.template
                )

                val activeSession = withContext(Dispatchers.Default) {
                    LlmInferenceSession.createFromOptions(
                        inference,
                        newSessionOptions()
                    )
                }

                session = activeSession

                val listener = ProgressListener<String> { partial, done ->

                    synchronized(buffer) {
                        if (
                            !partial.isNullOrEmpty() &&
                            !markerFound.get() &&
                            requestId.get() == myRequest
                        ) {
                            buffer.append(partial)
                        }
                    }

                    emitText(done)

                    // Do not cancel or close the native session here.
                    // Wait for the generation future to finish.
                }

                activeSession.addQueryChunk(prompt)

                val future =
                    activeSession.generateResponseAsync(listener)

                generationStarted = true

                future.addListener({
                    try {
                        val full = future.get()

                        if (requestId.get() == myRequest) {
                            synchronized(buffer) {
                                if (
                                    !markerFound.get() &&
                                    full.isNotEmpty()
                                ) {
                                    buffer.clear()
                                    buffer.append(full)
                                }
                            }
                        }

                        completion.complete(Unit)

                    } catch (t: Throwable) {
                        completion.completeExceptionally(
                            t.cause ?: t
                        )
                    }
                }, Executor { it.run() })

                completion.await()

                if (requestId.get() == myRequest) {
                    emitText(true)

                    val finalText = synchronized(buffer) {
                        LlmStop.clean(buffer.toString()).text.trim()
                    }

                    trySend(
                        LlmClient.Event.TextCompleted(finalText)
                    )
                }

            } catch (t: kotlinx.coroutines.CancellationException) {
                throw t

            } catch (t: Throwable) {
                Log.e(TAG, "Generation failed", t)

                if (requestId.get() == myRequest) {
                    trySend(LlmClient.Event.Error(t))
                }

            } finally {
                withContext(NonCancellable + Dispatchers.Default) {

                    // Keep the mutex locked until native inference ends.
                    if (generationStarted) {
                        runCatching { completion.await() }
                    }

                    runCatching { session?.close() }
                        .onFailure {
                            Log.e(TAG, "Session close failed", it)
                        }

                    Log.i(TAG, "Previous session released")
                }
            }
        }
    }

    override fun cancelResponse() {
        // Stop delivering the old response immediately.
        // Do not forcibly close a running native session.
        requestId.incrementAndGet()

        Log.i(TAG, "Response interrupted")
    }

    override fun close() {
        requestId.incrementAndGet()

        if (generationMutex.tryLock()) {
            try {
                runCatching { llmInference?.close() }
                llmInference = null
            } finally {
                generationMutex.unlock()
            }
        }
    }
}
