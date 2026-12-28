"""Local discovery, dispatch, profile and chat tests without hardware or weights."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import __main__ as cli
from .chat import session
from .runtime import preset


class Commands(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        library = patch.object(cli, "LIBRARY", self.root)
        library.start()
        self.addCleanup(library.stop)

    def test_names(self):
        a = self.root / "Model-One.shnf"
        a.touch()
        self.assertEqual(cli.resolve("MODEL-"), a)
        (self.root / "Model-Two.shnf").touch()
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            cli.resolve("model-")
        with self.assertRaises(ValueError):
            cli.resolve("missing")

    def test_discovery(self):
        a = self.root / "a-00001-of-00002.gguf"
        a.touch()
        (self.root / "a-00002-of-00002.gguf").touch()
        (self.root / "copy.gguf").symlink_to(a)
        self.assertEqual(list(cli.discover([self.root])), [a])
        self.assertEqual(cli.destination(a, self.root), self.root / "a.shnf")

    def test_dry_run(self):
        source = self.root / "local.gguf"
        source.touch()
        record = {
            "format": "GGUF",
            "architecture": "qwen35",
            "decoder": "pipeline",
            "bytes": 123,
        }
        with (
            patch.object(cli, "inspect", return_value=record),
            patch.object(cli, "compile_model") as write,
            redirect_stdout(io.StringIO()),
        ):
            cli.main(
                ["models", "compile", "--all", "--root", str(self.root), "--dry-run"]
            )
            cli.main(["compile", str(source), "--dry-run", "--optimize", "maximum"])
        write.assert_not_called()

    def test_no_profile_injection(self):
        profile = self.root / "profile.json"
        profile.write_text('{"args":["--serve","8080"]}')
        with (
            patch("forge.runtime.profile", return_value=profile),
            self.assertRaises(ValueError),
        ):
            preset("unused")

    def test_run_interactive(self):
        a = self.root / "Model-One.shnf"
        a.touch()
        with patch("forge.chat.chat") as start:
            cli.main(["run", "model-one", "--tuned"])
            start.assert_called_once_with(a, tuned=True)

    def test_session(self):
        sizes = []

        def tokens(e, history, tools):
            sizes.append(len(history))
            return [1], set()

        e = SimpleNamespace(
            chat_ids=tokens,
            cfg=SimpleNamespace(ctx=10),
            generate=lambda ids, n: iter([0, 1, 2]),
        )
        b = SimpleNamespace(decode=lambda t: [b"\xc3", b"\xa9\x1b"][t], end={2})
        text = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO("one\ntwo\n/reset\nthree\n/exit\n")),
            redirect_stderr(io.StringIO()),
            redirect_stdout(text),
        ):
            session(e, b, 3)
        self.assertEqual(sizes, [1, 3, 1])
        self.assertEqual(text.getvalue(), "é\né\né\n")


if __name__ == "__main__":
    unittest.main()
