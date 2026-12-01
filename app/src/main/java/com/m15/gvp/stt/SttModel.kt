package com.m15.gvp.stt

import android.content.Context
import java.io.File

data class SttModelSpec(
    val id: String,
    val displayName: String,
    val baseUrl: String,
    val encoder: String,
    val decoder: String,
    val joiner: String,
    val tokens: String = "tokens.txt",
    val approxSizeMb: Int,
) {
    val files: List<String>
        get() = listOf(encoder, decoder, joiner, tokens)

    fun url(fileName: String): String = "$baseUrl/$fileName"

    fun storageDir(context: Context): File =
        File(context.filesDir, "stt/$id")

    fun downloadDest(context: Context, fileName: String): File =
        File(storageDir(context), fileName).also {
            it.parentFile?.mkdirs()
        }

    fun resolve(context: Context, fileName: String): File? {
        val own = File(storageDir(context), fileName)
        if (own.exists() && own.length() > 0) return own

        val pushed = File("/data/local/tmp", fileName)
        if (pushed.exists() && pushed.length() > 0) return pushed

        if (id == GvpSttModel.DEFAULT.id) {
            val legacy = File(context.filesDir, fileName)
            if (legacy.exists() && legacy.length() > 0) return legacy
        }

        return null
    }

    fun isDownloaded(context: Context): Boolean =
        files.all { resolve(context, it) != null }

    fun path(context: Context, fileName: String): String =
        resolve(context, fileName)?.absolutePath
            ?: File(storageDir(context), fileName).absolutePath
}

object GvpSttModel {

    private fun repo(name: String) =
        "https://huggingface.co/csukuangfj/$name/resolve/main"

    val SEDA_TR = SttModelSpec(
        id = "seda-tr-v0.1",
        displayName = "SEDA Turkce (int8)",
        baseUrl = "https://huggingface.co/atasoglu/seda-v0.1/resolve/main",
        encoder = "encoder.int8.onnx",
        decoder = "decoder.onnx",
        joiner = "joiner.int8.onnx",
        tokens = "tokens.txt",
        approxSizeMb = 73,
    )

    val ZIPFORMER_EN_06_26_INT8 = SttModelSpec(
        id = "zipformer-en-2023-06-26-int8",
        displayName = "Zipformer EN 2023-06-26 (int8)",
        baseUrl = repo("sherpa-onnx-streaming-zipformer-en-2023-06-26"),
        encoder = "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        decoder = "decoder-epoch-99-avg-1-chunk-16-left-128.onnx",
        joiner = "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        approxSizeMb = 73,
    )

    val ZIPFORMER_EN_GIGA_06_21_INT8 = SttModelSpec(
        id = "zipformer-en-libri-giga-2023-06-21-int8",
        displayName = "Zipformer EN Libri+GigaSpeech 2023-06-21 (int8)",
        baseUrl = repo("sherpa-onnx-streaming-zipformer-en-2023-06-21"),
        encoder = "encoder-epoch-99-avg-1.int8.onnx",
        decoder = "decoder-epoch-99-avg-1.onnx",
        joiner = "joiner-epoch-99-avg-1.int8.onnx",
        approxSizeMb = 190,
    )

    val ZIPFORMER_EN_06_26_FLOAT = SttModelSpec(
        id = "zipformer-en-2023-06-26-float",
        displayName = "Zipformer EN 2023-06-26 (float, highest accuracy)",
        baseUrl = repo("sherpa-onnx-streaming-zipformer-en-2023-06-26"),
        encoder = "encoder-epoch-99-avg-1-chunk-16-left-128.onnx",
        decoder = "decoder-epoch-99-avg-1-chunk-16-left-128.onnx",
        joiner = "joiner-epoch-99-avg-1-chunk-16-left-128.onnx",
        approxSizeMb = 265,
    )

    val CATALOG: List<SttModelSpec> = listOf(
        SEDA_TR,
        ZIPFORMER_EN_06_26_INT8,
        ZIPFORMER_EN_GIGA_06_21_INT8,
        ZIPFORMER_EN_06_26_FLOAT
    )

    val DEFAULT: SttModelSpec = ZIPFORMER_EN_06_26_INT8

    fun byId(id: String?): SttModelSpec =
        CATALOG.firstOrNull { it.id == id } ?: DEFAULT
}
