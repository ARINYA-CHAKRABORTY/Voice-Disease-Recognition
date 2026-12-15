package com.unscripted.voicevital

import com.unscripted.voicevital.ml.ModelFiles
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class ModelMigrationTest {
    @get:Rule val dir = TemporaryFolder()
    private val hash = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

    @Test fun migrateAndRecoverFromInterruption() {
        val dest = File(dir.root, "model")
        val old = dir.newFile("source").apply { writeText("abc") }
        dir.newFile("model.part").writeText("ab")
        assertEquals(dest, ModelFiles.migrate(dest, listOf(old), hash))
        assertFalse(old.exists())
        assertEquals("abc", dest.readText())
        assertEquals(dest, ModelFiles.migrate(dest, listOf(old), hash))
    }

    @Test fun unknownModelNeverDeleted() {
        val dest = File(dir.root, "model")
        val old = dir.newFile("source").apply { writeText("bad") }
        assertTrue(runCatching { ModelFiles.migrate(dest, listOf(old), hash) }.isFailure)
        assertFalse(dest.exists())
        dest.writeText("abc")
        assertEquals(dest, ModelFiles.migrate(dest, listOf(old), hash))
        assertEquals("bad", old.readText())
    }

    @Test fun verifiedDuplicateCleanedUpAfterRestart() {
        val dest = dir.newFile("model").apply { writeText("abc") }
        val old = dir.newFile("source").apply { writeText("abc") }
        ModelFiles.migrate(dest, listOf(old), hash)
        assertFalse(old.exists())
        assertTrue(ModelFiles.matches(dest, hash))
    }

    @Test fun corruptPrivateModelRejectedWithoutDeletingIt() {
        val dest = dir.newFile("model").apply { writeText("damaged") }
        assertTrue(runCatching { ModelFiles.migrate(dest, emptyList(), hash) }.isFailure)
        assertEquals("damaged", dest.readText())
    }
}
