"""Offline tests with a synthetic bundle and a temporary directory."""

import hashlib
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import precision_volume as volume


def digest(data):
    return hashlib.sha256(data).hexdigest()


class VolumeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.args = self.root, "123456-1", "c" * 64
        self.path = self.root / f"spt-precision-{self.args[1]}-{self.args[2]}.age"
        self.data = b"synthetic calibration fixture" * 3000
        self.pin = {"bytes": len(self.data), "sha256": digest(self.data)}
        stub = patch.object(volume, "descriptor", return_value=self.pin)
        stub.start()
        self.addCleanup(stub.stop)

    def test_slot_and_receipt_validation(self):
        for run, commitment in (
            ("1-2", "a" * 64),
            ("../2-1", "a" * 64),
            ("2-1", "a" * 63),
            ("2-1", "../" + "a" * 61),
            ("2-1", "A" * 64),
        ):
            with self.subTest(run=run, commitment=commitment), self.assertRaises(ValueError):
                volume.cleanup(self.root, run, commitment, "f" * 64)
        with self.assertRaises(ValueError):
            volume.cleanup(*self.args, "invalid")

    def test_only_visibility_is_retried(self):
        body = self.data + b"x" * 256
        with patch("precision_volume.time.sleep") as sleep:
            with self.assertRaises(TimeoutError):
                volume.cleanup(*self.args, digest(body))
            self.assertEqual(sum(call.args[0] for call in sleep.call_args_list), 31)
            sleep.reset_mock()
            sleep.side_effect = lambda _: self.path.write_bytes(body)
            volume.cleanup(*self.args, digest(body))
            sleep.assert_called_once_with(1)
        self.assertFalse(self.path.exists())

    def test_cleanup_waits_for_absence_without_repeating_delete(self):
        body = self.data + b"x" * 256
        self.path.write_bytes(body)
        unlink = os.unlink
        with (
            patch.object(volume.os, "unlink") as delete,
            patch.object(volume.time, "sleep", side_effect=lambda _: unlink(self.path)) as sleep,
        ):
            volume.cleanup(*self.args, digest(body))
        delete.assert_called_once()
        sleep.assert_called_once_with(1)
        self.assertFalse(self.path.exists())

    def test_cleanup_times_out_and_never_deletes_a_replacement(self):
        body = self.data + b"x" * 256
        self.path.write_bytes(body)
        unlink = os.unlink

        def replace(name, *, dir_fd):
            unlink(name, dir_fd=dir_fd)
            self.path.symlink_to("missing")

        with (
            patch.object(volume.os, "unlink", side_effect=replace) as delete,
            patch.object(volume.time, "sleep") as sleep,
            self.assertRaisesRegex(TimeoutError, "still visible"),
        ):
            volume.cleanup(*self.args, digest(body))
        delete.assert_called_once()
        self.assertEqual(sum(call.args[0] for call in sleep.call_args_list), 31)
        self.assertTrue(self.path.is_symlink())

    def test_cleanup_requires_exact_regular_object_and_root(self):
        other = self.root / "unrelated"
        body = self.data + b"x" * 256
        other.write_bytes(body)
        self.path.symlink_to(other)
        with self.assertRaises(OSError):
            volume.cleanup(*self.args, digest(body))
        self.assertTrue(self.path.is_symlink())
        self.path.unlink()
        self.path.write_bytes(body)
        link = self.root / "alias"
        link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            volume.cleanup(link, *self.args[1:], digest(body))
        with self.assertRaises(ValueError):
            volume.cleanup(*self.args, digest(self.data))
        self.assertEqual(self.path.read_bytes(), body)
        volume.cleanup(*self.args, digest(body))
        self.assertEqual(other.read_bytes(), body)

    def test_reject_invalid_sizes_even_with_matching_digest(self):
        for body in (b"short", self.data + b"x" * 8192):
            self.path.write_bytes(body)
            with self.assertRaises(ValueError):
                volume.cleanup(*self.args, digest(body))
            self.assertTrue(self.path.exists())

    @unittest.skipUnless(importlib.util.find_spec("pyrage"), "requires pyrage")
    def test_roundtrip_and_no_overwrite(self):
        import pyrage

        key = pyrage.x25519.Identity.generate()
        recipient = str(key.to_public())
        for body in (self.data[:-1], self.data[::-1]):
            with self.assertRaises(ValueError):
                volume.publish(*self.args, recipient, body)
        self.assertFalse(self.path.exists())
        expected = volume.publish(*self.args, recipient, self.data)
        sealed = self.path.read_bytes()
        self.assertEqual(expected, digest(sealed))
        self.assertNotIn(self.data[:128], sealed)
        self.assertEqual(pyrage.decrypt(sealed, [key]), self.data)
        with self.assertRaises(FileExistsError):
            volume.publish(*self.args, recipient, self.data)
        self.assertEqual(self.path.read_bytes(), sealed)
        self.assertEqual(volume.consume(*self.args, str(key), expected), self.data)
        self.assertFalse(self.path.exists())

    @unittest.skipUnless(importlib.util.find_spec("pyrage"), "requires pyrage")
    def test_preserve_on_decrypt_digest_or_plaintext_failure(self):
        import pyrage

        key = pyrage.x25519.Identity.generate()
        expected = volume.publish(*self.args, str(key.to_public()), self.data)
        wrong = str(pyrage.x25519.Identity.generate())
        with self.assertRaises(ValueError):
            volume.consume(*self.args, wrong, expected)
        with self.assertRaises(ValueError):
            volume.consume(*self.args, str(key), "0" * 64)
        self.pin["sha256"] = digest(self.data[::-1])
        with self.assertRaises(ValueError):
            volume.consume(*self.args, str(key), expected)
        self.assertEqual(digest(self.path.read_bytes()), expected)

    @unittest.skipUnless(importlib.util.find_spec("pyrage"), "requires pyrage")
    def test_publish_is_exclusive_and_writes_once_even_if_invisible(self):
        import pyrage

        recipient = str(pyrage.x25519.Identity.generate().to_public())
        other = self.root / "outside"
        self.path.symlink_to(other)
        with self.assertRaises(FileExistsError):
            volume.publish(*self.args, recipient, self.data)
        self.assertFalse(other.exists())
        self.path.unlink()
        with (
            patch.object(volume, "_read", side_effect=TimeoutError),
            patch.object(volume.os, "open", wraps=os.open) as opened,
            self.assertRaises(TimeoutError),
        ):
            volume.publish(*self.args, recipient, self.data)
        self.assertEqual(sum(bool(c.args[1] & os.O_CREAT) for c in opened.call_args_list), 1)
        self.assertTrue(self.path.exists())
