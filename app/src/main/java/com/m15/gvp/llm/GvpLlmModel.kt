package com.m15.gvp.llm

import android.content.Context
import com.google.mediapipe.tasks.genai.llminference.LlmInference.Backend
import java.io.File

data class LlmModelSpec(
    val id: String,
    val displayName: String,
    val fileName: String,
    val url: String,
    val approxSizeMb: Int,
    val authGated: Boolean,
    val template: ChatTemplate,
    val backend: Backend = Backend.CPU,
    val maxTokens: Int = 1024,
    val temperature: Float = 0.7f,
    val topK: Int = 40,
    val topP: Float = 0.95f,
) {
    fun downloadDest(context: Context): File =
        File(context.filesDir, fileName)

    @Synchronized
    fun resolve(context: Context): File? {
        val downloaded = downloadDest(context)

        if (id == "gemma3-1b-q4") {
            val expectedSize = 554661246L

            if (downloaded.exists() &&
                downloaded.length() == expectedSize
            ) {
                return downloaded
            }

            val tmp = File(
                context.filesDir,
                fileName + ".part"
            )

            try {
                context.assets.open(fileName).use { input ->
                    tmp.outputStream().use { output ->
                        input.copyTo(output, 1024 * 1024)
                    }
                }

                if (tmp.length() == expectedSize) {
                    downloaded.delete()

                    if (tmp.renameTo(downloaded)) {
                        return downloaded
                    }
                }
            } catch (e: Exception) {
                android.util.Log.e(
                    "GVP.LLM",
                    "Bundled model extraction failed",
                    e
                )
            } finally {
                tmp.delete()
            }
        } else {
            if (downloaded.exists() &&
                downloaded.length() > 0
            ) {
                return downloaded
            }
        }

        val pushed = File("/data/local/tmp", fileName)

        if (pushed.exists() && pushed.length() > 0) {
            return pushed
        }

        return null
    }

    fun isDownloaded(context: Context): Boolean =
        resolve(context) != null
}

object GvpLlmModel {

    private const val HF = "https://huggingface.co"

    private fun litertUrl(repo: String, file: String) =
        "$HF/litert-community/$repo/resolve/main/$file"

    val QWEN_0_5B = LlmModelSpec(
        id = "qwen2.5-0.5b-q8",
        displayName = "Qwen2.5-0.5B-Instruct (q8)",
        fileName = "Qwen2.5-0.5B-Instruct_multi-prefill-seq_q8_ekv1280.task",
        url = litertUrl(
            "Qwen2.5-0.5B-Instruct",
            "Qwen2.5-0.5B-Instruct_multi-prefill-seq_q8_ekv1280.task"
        ),
        approxSizeMb = 530,
        authGated = false,
        template = ChatTemplate.CHATML,
    )

    val QWEN_1_5B = LlmModelSpec(
        id = "qwen2.5-1.5b-q8",
        displayName = "Qwen2.5-1.5B-Instruct (q8)",
        fileName = "Qwen2.5-1.5B-Instruct_multi-prefill-seq_q8_ekv1280.task",
        url = litertUrl(
            "Qwen2.5-1.5B-Instruct",
            "Qwen2.5-1.5B-Instruct_multi-prefill-seq_q8_ekv1280.task"
        ),
        approxSizeMb = 1650,
        authGated = false,
        template = ChatTemplate.CHATML,
    )

    val PHI_4_MINI = LlmModelSpec(
        id = "phi-4-mini-q8",
        displayName = "Phi-4-mini-instruct (q8)",
        fileName = "Phi-4-mini-instruct_multi-prefill-seq_q8_ekv1280.task",
        url = litertUrl(
            "Phi-4-mini-instruct",
            "Phi-4-mini-instruct_multi-prefill-seq_q8_ekv1280.task"
        ),
        approxSizeMb = 4100,
        authGated = false,
        template = ChatTemplate.PHI,
    )

    val GEMMA3_1B = LlmModelSpec(
        id = "gemma3-1b-q4",
        displayName = "Gemma 3 1B Q4 - Embedded",
        fileName = "Gemma3-1B-IT_multi-prefill-seq_q4_ekv2048.task",
        url = "https://github.com/simgereklam/droidkaigi2026-app-gvp/releases/download/gemma-q4/Gemma3-1B-IT_multi-prefill-seq_q4_ekv2048.task",
        approxSizeMb = 529,
        authGated = false,
        template = ChatTemplate.GEMMA,
        backend = Backend.CPU,
        maxTokens = 1024,
        temperature = 0.7f,
        topK = 40,
        topP = 0.95f,
    )

    val CATALOG: List<LlmModelSpec> = listOf(
        GEMMA3_1B,
        QWEN_0_5B,
        QWEN_1_5B,
        PHI_4_MINI
    )

    val DEFAULT: LlmModelSpec = GEMMA3_1B

    fun byId(id: String?): LlmModelSpec =
        CATALOG.firstOrNull { it.id == id } ?: DEFAULT
}
