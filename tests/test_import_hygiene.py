"""Core package must import without the optional vision stack (torchvision)."""
import subprocess
import sys
import textwrap


def test_snn_pack_imports_without_torchvision():
    code = textwrap.dedent(
        """
        import sys
        class _Block:
            def find_spec(self, name, path=None, target=None):
                if name == "torchvision" or name.startswith("torchvision."):
                    raise ImportError("torchvision blocked for hygiene test")
                return None
        sys.meta_path.insert(0, _Block())
        sys.path.insert(0, "src")
        import snn_pack.utils  # noqa: F401  (must not import torchvision at module load)
        print("OK")
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "OK" in r.stdout
