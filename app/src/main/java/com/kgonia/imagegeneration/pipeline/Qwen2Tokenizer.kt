package com.kgonia.imagegeneration.pipeline

import java.io.File
import java.nio.charset.StandardCharsets
import java.text.Normalizer
import java.util.regex.Pattern
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

data class TokenizedPrompt(
    val inputIds: LongArray,
    val attentionMask: LongArray,
    val additiveMask: FloatArray,
    val tokenCount: Int,
)

class Qwen2Tokenizer(
    vocabFile: File,
    mergesFile: File,
) {
    private val vocab = Json.parseToJsonElement(vocabFile.readText()).jsonObject
        .mapValues { it.value.jsonPrimitive.int }
    private val mergeRanks = buildMap {
        mergesFile.useLines { lines ->
            var rank = 0
            lines.forEach { line ->
                if (line.isNotBlank() && !line.startsWith("#")) {
                    val split = line.indexOf(' ')
                    check(split > 0) { "Invalid BPE merge: $line" }
                    put(pairKey(line.substring(0, split), line.substring(split + 1)), rank++)
                }
            }
        }
    }
    private val bpeCache = HashMap<String, List<String>>()
    private val byteEncoder = buildByteEncoder()
    private val addedTokens = mapOf(
        "<|endoftext|>" to 151643,
        "<|im_start|>" to 151644,
        "<|im_end|>" to 151645,
        "<think>" to 151667,
        "</think>" to 151668,
    )

    fun encodePrompt(prompt: String, maxLength: Int = 512): TokenizedPrompt {
        val rendered = "<|im_start|>user\n$prompt<|im_end|>\n" +
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        val tokens = encode(Normalizer.normalize(rendered, Normalizer.Form.NFC))
        require(tokens.size <= maxLength) { "Prompt token count ${tokens.size} exceeds $maxLength" }
        val ids = LongArray(maxLength) { PAD_TOKEN_ID }
        val attention = LongArray(maxLength)
        tokens.forEachIndexed { index, id ->
            ids[index] = id.toLong()
            attention[index] = 1
        }
        val additive = FloatArray(maxLength * maxLength)
        for (query in 0 until maxLength) {
            for (key in 0 until maxLength) {
                additive[query * maxLength + key] =
                    if (key <= query && attention[key] == 1L) 0f else BLOCKED_VALUE
            }
        }
        return TokenizedPrompt(ids, attention, additive, tokens.size)
    }

    private fun encode(text: String): List<Int> {
        val result = ArrayList<Int>()
        var offset = 0
        while (offset < text.length) {
            val match = addedTokens.entries
                .mapNotNull { entry ->
                    val index = text.indexOf(entry.key, offset)
                    if (index >= 0) Triple(index, entry.key, entry.value) else null
                }
                .minWithOrNull(compareBy<Triple<Int, String, Int>> { it.first }.thenByDescending { it.second.length })
            val end = match?.first ?: text.length
            if (end > offset) encodeOrdinary(text.substring(offset, end), result)
            if (match == null) break
            result += match.third
            offset = match.first + match.second.length
        }
        return result
    }

    private fun encodeOrdinary(text: String, output: MutableList<Int>) {
        val matcher = PRETOKEN_PATTERN.matcher(text)
        var consumed = 0
        while (matcher.find()) {
            check(matcher.start() == consumed) { "Tokenizer regex left unmatched text at $consumed" }
            consumed = matcher.end()
            val encoded = buildString {
                matcher.group().toByteArray(StandardCharsets.UTF_8).forEach { byte ->
                    append(byteEncoder[byte.toInt() and 0xff])
                }
            }
            bpe(encoded).forEach { symbol ->
                output += vocab[symbol] ?: error("BPE symbol absent from vocabulary: $symbol")
            }
        }
        check(consumed == text.length) { "Tokenizer regex stopped at $consumed/${text.length}" }
    }

    private fun bpe(token: String): List<String> = bpeCache.getOrPut(token) {
        var symbols = token.map(Char::toString)
        while (symbols.size > 1) {
            var bestRank = Int.MAX_VALUE
            var bestLeft: String? = null
            var bestRight: String? = null
            for (index in 0 until symbols.lastIndex) {
                val rank = mergeRanks[pairKey(symbols[index], symbols[index + 1])] ?: continue
                if (rank < bestRank) {
                    bestRank = rank
                    bestLeft = symbols[index]
                    bestRight = symbols[index + 1]
                }
            }
            if (bestLeft == null || bestRight == null) break
            val merged = ArrayList<String>(symbols.size)
            var index = 0
            while (index < symbols.size) {
                if (index < symbols.lastIndex && symbols[index] == bestLeft && symbols[index + 1] == bestRight) {
                    merged += bestLeft + bestRight
                    index += 2
                } else {
                    merged += symbols[index++]
                }
            }
            symbols = merged
        }
        symbols
    }

    private fun buildByteEncoder(): Array<String> {
        val visible = mutableListOf<Int>().apply {
            addAll(33..126)
            addAll(161..172)
            addAll(174..255)
        }
        val codePoints = visible.toMutableList()
        var extra = 0
        for (byte in 0..255) {
            if (byte !in visible) {
                visible += byte
                codePoints += 256 + extra++
            }
        }
        return Array(256) { byte ->
            val index = visible.indexOf(byte)
            String(Character.toChars(codePoints[index]))
        }
    }

    private fun pairKey(left: String, right: String) = "$left\u0000$right"

    companion object {
        const val PAD_TOKEN_ID = 151643L
        const val BLOCKED_VALUE = -10000f
        private val PRETOKEN_PATTERN = Pattern.compile(
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|" +
                " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        )
    }
}
