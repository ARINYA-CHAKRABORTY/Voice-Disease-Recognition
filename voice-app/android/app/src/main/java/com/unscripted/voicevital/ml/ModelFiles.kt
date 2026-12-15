package com.unscripted.voicevital.ml

import android.content.Context
import java.io.File
import java.security.MessageDigest
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/** External storage is an import location only. ONNX always opens the private file. */
object ModelFiles {
    private const val NAME = "voice_vital.onnx"
    private fun target(context: Context) = File(context.noBackupFilesDir, NAME)
    private fun legacy(context: Context) = listOfNotNull(
        File(context.filesDir, NAME),
        context.getExternalFilesDir(null)?.let { File(it, NAME) }
    )

    fun available(context: Context) = target(context).isFile || legacy(context).any { it.isFile }

    fun prepare(context: Context, expected: String): File? =
        migrate(target(context), legacy(context), expected)

    internal fun matches(file: File, expected: String): Boolean {
        if (!file.isFile || file.length() == 0L) return false
        val hash = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(128 * 1024)
            while (true) {
                val n = input.read(buffer)
                if (n < 0) break
                hash.update(buffer, 0, n)
            }
        }
        return hash.digest().joinToString("") { "%02x".format(it) } == expected
    }

    /** IO thread only. Retry interrupted imports without losing the original. */
    @Synchronized
    internal fun migrate(dest: File, sources: List<File>, expected: String): File? {
        val temp = File(dest.parentFile, dest.name + ".part")
        Files.deleteIfExists(temp.toPath())
        val existing = sources.filter { it.isFile }
        if (existing.isEmpty()) {
            if (!dest.isFile) return null
            check(matches(dest, expected)) { "Offline model verification failed. Import the correct model again." }
            return dest
        }
        if (!matches(dest, expected)) {
            val source = existing.firstOrNull { matches(it, expected) }
                ?: error("Incorrect offline model. The original was left in place.")
            try {
                source.inputStream().use { input ->
                    temp.outputStream().use { output ->
                        input.copyTo(output, 128 * 1024)
                        output.fd.sync()
                    }
                }
                check(matches(temp, expected)) { "Model copy failed verification. Original retained." }
                Files.move(temp.toPath(), dest.toPath(), StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING)
            } finally {
                temp.delete()
            }
        }
        // Only remove exact duplicates. Unknown or newer files belong to the owner.
        for (source in existing) {
            if (matches(source, expected)) {
                check(source.delete() || !source.exists()) {
                    "Private model ready, but a second copy remains. Reopen the app to retry cleanup."
                }
            }
        }
        return dest
    }
}
