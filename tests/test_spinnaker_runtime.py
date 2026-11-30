"""Camera-free checks for espi_live.spinnaker_runtime (macOS SDK loading).

ctypes.CDLL is replaced with a mock and the SDK folder is a temporary one, so
nothing is loaded and the checks run the same on every platform.

Run from the project root:  PYTHONPATH=src python -m unittest discover -s tests
"""

import ctypes
import os
import sys
import tempfile
import unittest
from unittest import mock

from espi_live import paths, spinnaker_runtime as runtime


def make_sdk(root, content=b"\xcf\xfa\xed\xfe mach-o"):
    """Write a fake third_party/spinnaker-4.4/macos-arm64 folder.

    Args: root is the project root to write under; content is what each
        library file holds.
    Returns: The SDK folder path.
    """
    folder = os.path.join(root, "third_party", runtime.SDK_SUBDIR)
    os.makedirs(os.path.join(folder, "lib"))
    os.makedirs(os.path.join(folder, "gentl"))
    for name in runtime.LIBRARIES:
        with open(os.path.join(folder, "lib", name), "wb") as handle:
            handle.write(content)
    with open(os.path.join(folder, "gentl", runtime.CTI_NAME), "wb") as handle:
        handle.write(content)
    return folder


class PrepareTests(unittest.TestCase):
    """prepare(): what runs before PySpin is imported."""

    def setUp(self):
        """Start each test with nothing prepared, a temp project and a mock CDLL.

        Args: None.
        Returns: None.
        """
        self.root = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.root, ignore_errors=True))
        for name, value in (("_result", None), ("_handles", []), ("_failure", "")):
            patcher = mock.patch.object(runtime, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patches = [mock.patch.object(paths, "PROJECT_ROOT", self.root),
                   mock.patch.object(runtime, "SYSTEM_LIBRARY",
                                     os.path.join(self.root, "no-system", "libSpinnaker.4.dylib")),
                   mock.patch.object(runtime, "SYSTEM_GENTL",
                                     os.path.join(self.root, "no-system", "Spinnaker_GenTL.cti")),
                   mock.patch.dict(sys.modules, {"PySpin": None})]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        self.cdll = mock.patch.object(runtime.ctypes, "CDLL").start()
        self.real_installed = runtime.pyspin_installed
        self.installed = mock.patch.object(runtime, "pyspin_installed", return_value=True).start()
        self.addCleanup(mock.patch.stopall)
        self.env = {}

    def test_does_nothing_off_macos(self):
        """Windows and Linux load PySpin as before: nothing is preloaded.

        Args: None.
        Returns: None.
        """
        make_sdk(self.root)
        self.assertEqual(runtime.prepare(platform="linux", environ=self.env), "")
        self.cdll.assert_not_called()
        self.assertEqual(self.env, {})

    def test_already_imported_pyspin_needs_nothing(self):
        """A PySpin that is already imported has its libraries loaded already.

        Args: None.
        Returns: None.
        """
        make_sdk(self.root)
        with mock.patch.dict(sys.modules, {"PySpin": object()}):
            self.assertEqual(runtime.prepare(platform="darwin", environ=self.env),
                             "PySpin already loaded")
        self.cdll.assert_not_called()

    def test_system_install_used_without_copy(self):
        """FLIR's own install in /usr/local/lib is used when there is no copy.

        Args: None.
        Returns: None.
        """
        with mock.patch.object(runtime.os.path, "exists",
                               side_effect=lambda path: path == runtime.SYSTEM_LIBRARY):
            self.assertEqual(runtime.prepare(platform="darwin", environ=self.env), "system")
        self.cdll.assert_not_called()

    def test_repo_copy_wins_over_system_install(self):
        """The copy matches the wheel exactly, so an older FLIR install never wins.

        Args: None.
        Returns: None.
        """
        folder = make_sdk(self.root)
        real_exists = os.path.exists
        with mock.patch.object(runtime.os.path, "exists",
                               side_effect=lambda path: path == runtime.SYSTEM_LIBRARY
                               or real_exists(path)):
            self.assertEqual(runtime.prepare(platform="darwin", environ=self.env),
                             f"repo copy at {folder}")
        self.assertEqual(self.cdll.call_count, len(runtime.LIBRARIES))

    def test_pyspin_not_installed_names_python_and_script(self):
        """A Python without the wheel (the 3.14 dev .venv) is told what it needs.

        Args: None.
        Returns: None.
        """
        make_sdk(self.root)
        self.installed.return_value = False
        with self.assertRaises(ImportError) as caught:
            runtime.prepare(platform="darwin", environ=self.env)
        text = str(caught.exception)
        self.assertIn("Python %d.%d" % sys.version_info[:2], text)
        self.assertIn("3.12", text)
        self.assertIn(runtime.SETUP_SCRIPT, text)
        self.cdll.assert_not_called()

    def test_pyspin_installed_asks_the_import_system(self):
        """pyspin_installed() finds a module without importing it.

        Args: None.
        Returns: None.
        """
        with mock.patch.object(runtime.importlib.util, "find_spec",
                               side_effect=[None, object()]) as finder:
            self.assertFalse(self.real_installed())
            self.assertTrue(self.real_installed())
        finder.assert_called_with("PySpin")

    def test_system_install_gets_gentl_default(self):
        """A system install outside zsh still finds FLIR's GenTL producer.

        Args: None.
        Returns: None.
        """
        wanted = {runtime.SYSTEM_LIBRARY, runtime.SYSTEM_GENTL}
        with mock.patch.object(runtime.os.path, "exists",
                               side_effect=lambda path: path in wanted):
            runtime.prepare(platform="darwin", environ=self.env)
        self.assertEqual(self.env["SPINNAKER_GENTL64_CTI"], runtime.SYSTEM_GENTL)
        self.assertEqual(self.env["GENICAM_GENTL64_PATH"],
                         os.path.dirname(runtime.SYSTEM_GENTL))

    def test_loads_repo_copy_in_order(self):
        """Each library is loaded by absolute path, globally, in dependency order.

        Args: None.
        Returns: None.
        """
        folder = make_sdk(self.root)
        result = runtime.prepare(platform="darwin", environ=self.env)
        self.assertEqual(result, f"repo copy at {folder}")
        self.assertEqual(self.cdll.call_args_list,
                         [mock.call(os.path.join(folder, "lib", name), mode=ctypes.RTLD_GLOBAL)
                          for name in runtime.LIBRARIES])
        self.assertEqual(runtime.LIBRARIES[0], "libGCBase_clang140_v3_0.dylib")
        self.assertEqual(runtime.LIBRARIES[-3:], ("libSpinnaker.4.dylib",
                                                  "libSpinUpdate.4.dylib",
                                                  "libSpinVideo.4.dylib"))

    def test_keeps_loaded_libraries_referenced(self):
        """The loaded handles are kept, so the libraries stay loaded.

        Args: None.
        Returns: None.
        """
        make_sdk(self.root)
        runtime.prepare(platform="darwin", environ=self.env)
        self.assertEqual(len(runtime._handles), len(runtime.LIBRARIES))

    def test_sets_gentl_variables(self):
        """The copy's GenTL producer is what Spinnaker will load.

        Args: None.
        Returns: None.
        """
        folder = make_sdk(self.root)
        runtime.prepare(platform="darwin", environ=self.env)
        self.assertEqual(self.env["SPINNAKER_GENTL64_CTI"],
                         os.path.join(folder, "gentl", "Spinnaker_GenTL.cti"))
        self.assertEqual(self.env["GENICAM_GENTL64_PATH"], os.path.join(folder, "gentl"))

    def test_keeps_existing_gentl_variables(self):
        """Values set by the user (FLIR's zsh profile, say) are left alone.

        Args: None.
        Returns: None.
        """
        make_sdk(self.root)
        self.env.update(SPINNAKER_GENTL64_CTI="/mine.cti", GENICAM_GENTL64_PATH="/mine")
        runtime.prepare(platform="darwin", environ=self.env)
        self.assertEqual(self.env, {"SPINNAKER_GENTL64_CTI": "/mine.cti",
                                    "GENICAM_GENTL64_PATH": "/mine"})

    def test_override_folder(self):
        """ESPI_SPINNAKER_DIR names the SDK folder instead of third_party/.

        Args: None.
        Returns: None.
        """
        other = make_sdk(os.path.join(self.root, "elsewhere"))
        self.env[runtime.DIR_SETTING] = other
        self.assertEqual(runtime.prepare(platform="darwin", environ=self.env),
                         f"repo copy at {other}")

    def test_missing_folder_names_setup_script(self):
        """Without the SDK copy, the error says how to get it.

        Args: None.
        Returns: None.
        """
        with self.assertRaises(ImportError) as caught:
            runtime.prepare(platform="darwin", environ=self.env)
        self.assertIn(runtime.SETUP_SCRIPT, str(caught.exception))
        self.assertIn(runtime.SDK_SUBDIR, str(caught.exception))
        self.cdll.assert_not_called()

    def test_failed_load_names_library_and_script(self):
        """A missing Homebrew library is reported with the library that needed it.

        Args: None.
        Returns: None.
        """
        make_sdk(self.root)
        reason = "Library not loaded: /opt/homebrew/opt/ffmpeg@6/lib/libavcodec.60.dylib"
        self.cdll.side_effect = [mock.Mock()] * (len(runtime.LIBRARIES) - 1) + [OSError(reason)]
        with self.assertRaises(ImportError) as caught:
            runtime.prepare(platform="darwin", environ=self.env)
        text = str(caught.exception)
        self.assertIn("libSpinVideo.4.dylib", text)
        self.assertIn(reason, text)
        self.assertIn(runtime.SETUP_SCRIPT, text)

    def test_lfs_pointer_says_lfs_pull(self):
        """A clone without its LFS files says which pull fetches them.

        Args: None.
        Returns: None.
        """
        make_sdk(self.root, content=b"version https://git-lfs.github.com/spec/v1\noid sha256:0\n")
        with self.assertRaises(ImportError) as caught:
            runtime.prepare(platform="darwin", environ=self.env)
        self.assertIn('git lfs pull --include="spinnaker-4.4/macos-arm64/**"', str(caught.exception))
        self.cdll.assert_not_called()

    def test_unreadable_library_is_not_a_pointer(self):
        """A library that cannot be read is left for the loader to report.

        Args: None.
        Returns: None.
        """
        self.assertFalse(runtime.is_lfs_pointer(os.path.join(self.root, "missing.dylib")))

    def test_second_call_reuses_result(self):
        """The camera listing and every engine may prepare; it loads once.

        Args: None.
        Returns: None.
        """
        make_sdk(self.root)
        first = runtime.prepare(platform="darwin", environ=self.env)
        self.assertEqual(runtime.prepare(platform="darwin", environ=self.env), first)
        self.assertEqual(self.cdll.call_count, len(runtime.LIBRARIES))

    def test_failure_is_retried_on_the_next_call(self):
        """After the user fixes the problem, the next camera search succeeds.

        Args: None.
        Returns: None.
        """
        with self.assertRaises(ImportError):
            runtime.prepare(platform="darwin", environ=self.env)
        folder = make_sdk(self.root)
        self.assertEqual(runtime.prepare(platform="darwin", environ=self.env),
                         f"repo copy at {folder}")

    def test_description_before_after_and_on_failure(self):
        """description() reports what prepare() did, for --check and logs.

        Args: None.
        Returns: None.
        """
        with mock.patch.object(runtime, "_failure", ""):
            self.assertEqual(runtime.description(), "not prepared")
            with self.assertRaises(ImportError) as caught:
                runtime.prepare(platform="darwin", environ=self.env)
            self.assertEqual(runtime.description(), f"unavailable: {caught.exception}")
            folder = make_sdk(self.root)
            runtime.prepare(platform="darwin", environ=self.env)
            self.assertEqual(runtime.description(), f"repo copy at {folder}")

    def test_defaults_to_the_running_platform_and_process_environment(self):
        """With no arguments it reads sys.platform and os.environ.

        Args: None.
        Returns: None.
        """
        with mock.patch.object(runtime.sys, "platform", "win32"), \
                mock.patch.dict(os.environ, {}, clear=False):
            self.assertEqual(runtime.prepare(), "")


if __name__ == "__main__":
    unittest.main()
