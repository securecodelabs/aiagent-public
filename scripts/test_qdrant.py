import contextlib
import io
import json
import os
import subprocess
import unittest
from unittest.mock import patch

import qdrant


KEY = "test-only-key-for-local-fixtures-1234567890"
CONTAINER_ID = "a" * 64


def safe_container():
    return {"Id": CONTAINER_ID, "Name": "/" + qdrant.NAME,
            "Mounts": [{"Destination": "/qdrant/storage", "Type": "volume",
                        "Name": qdrant.VOLUME, "RW": True}],
            "Config": {"Labels": {qdrant.LABEL: "1"}, "Image": qdrant.IMAGE,
                       "Env": [qdrant.SERVER_KEY + "=" + KEY]},
            "HostConfig": {"PortBindings": {p: [{"HostIp": "127.0.0.1", "HostPort": host}]
                                           for p, host in qdrant.PORTS.items()}}}


class QdrantTests(unittest.TestCase):
    def test_create_uses_auth_and_loopback_without_secret_in_arguments(self):
        with patch.dict(os.environ, {"QDRANT_API_KEY": KEY}), patch.object(qdrant, "invoke", return_value="") as call:
            with contextlib.redirect_stdout(io.StringIO()):
                qdrant.start("wslc.exe")
            args = call.call_args.args[1]
            self.assertIn("127.0.0.1:6333:6333", args)
            self.assertIn("127.0.0.1:6334:6334", args)
            self.assertIn(qdrant.SERVER_KEY, args)
            self.assertNotIn(KEY, " ".join(args))
            self.assertEqual(call.call_args.kwargs["env"][qdrant.SERVER_KEY], KEY)

    def test_refuses_invalid_key_before_engine_access(self):
        for key in ("", "short", KEY + " ", KEY + "\x01", KEY + "\x7f", KEY + "é"):
            with patch.dict(os.environ, {"QDRANT_API_KEY": key}), patch.object(qdrant, "invoke") as call:
                with self.assertRaises(RuntimeError):
                    qdrant.start("docker")
                call.assert_not_called()

    def test_refuses_unsafe_existing_container(self):
        changes = [lambda x: x["Config"].update(Env=[]),
                   lambda x: x["Config"]["Env"].insert(0, qdrant.SERVER_KEY + "=duplicate"),
                   lambda x: x["Config"]["Env"].append("QDRANT__SERVICE__READ_ONLY_API_KEY=other"),
                   lambda x: x["Config"].update(Labels={}),
                   lambda x: x["Config"].update(Image="qdrant/qdrant:latest"),
                   lambda x: x["HostConfig"].update(NetworkMode="host"),
                   lambda x: x["HostConfig"]["PortBindings"]["6333/tcp"][0].update(HostIp="0.0.0.0")]
        for change in changes:
            info = safe_container()
            change(info)
            with self.assertRaises(RuntimeError):
                qdrant.validate_existing(info, KEY)

    def test_wsl_container_port_metadata(self):
        info = safe_container()
        mount = info["Mounts"][0]
        mount["ReadWrite"] = mount.pop("RW")
        info["Ports"] = info["HostConfig"].pop("PortBindings")
        qdrant.validate_existing(info, KEY)
        info["Ports"]["6334/tcp"][0]["HostIp"] = "0.0.0.0"
        with self.assertRaises(RuntimeError):
            qdrant.validate_existing(info, KEY)

    def test_safe_existing_container_can_restart(self):
        with patch.dict(os.environ, {"QDRANT_API_KEY": KEY}), patch.object(qdrant, "invoke", side_effect=[json.dumps({"Names": qdrant.NAME}), json.dumps([safe_container()]), ""]) as call:
            with contextlib.redirect_stdout(io.StringIO()):
                qdrant.start("docker")
            self.assertEqual(call.call_args.args[1], ["start", CONTAINER_ID])

    def test_wrong_storage_prevents_restart_and_removal(self):
        for changes in ({"Type": "bind"}, {"Name": "other"}, {"RW": False},
                        {"Destination": "/other"}):
            info = safe_container()
            info["Mounts"][0].update(changes)
            with self.assertRaises(RuntimeError):
                qdrant.validate_existing(info, KEY)
            with patch.object(qdrant, "inspect_existing", return_value=info), patch.object(qdrant, "invoke") as call:
                with self.assertRaises(RuntimeError):
                    qdrant.stop("docker")
                call.assert_not_called()

    def test_invalid_inspection_never_leaks_metadata_or_removes_by_name(self):
        listing = json.dumps({"Names": qdrant.NAME})
        for result in ([], [None], [safe_container(), safe_container()],
                       [dict(safe_container(), Id=KEY)], [dict(safe_container(), Name="/other")],
                       [dict(safe_container(), Mounts=None)], [dict(safe_container(), Config=KEY)]):
            stderr = io.StringIO()
            with patch("sys.argv", ["qdrant.py", "stop"]), contextlib.redirect_stderr(stderr), \
                    patch.object(qdrant, "invoke", side_effect=[listing, json.dumps(result)]) as call:
                self.assertEqual(qdrant.main(), 1)
                self.assertEqual(call.call_count, 2)
                self.assertNotIn(KEY, stderr.getvalue())
                self.assertNotIn("Traceback", stderr.getvalue())

    def test_stop_preserves_volume_and_rejects_unmanaged_containers(self):
        with patch.object(qdrant, "inspect_existing", return_value=safe_container()), patch.object(qdrant, "invoke") as call:
            with contextlib.redirect_stdout(io.StringIO()):
                qdrant.stop("docker")
            self.assertEqual(call.call_args.args[1], ["rm", "--force", CONTAINER_ID])
        with patch.object(qdrant, "inspect_existing", return_value={}), patch.object(qdrant, "invoke") as call:
            with self.assertRaises(RuntimeError):
                qdrant.stop("docker")
            call.assert_not_called()

    def test_engine_failure_does_not_expose_output(self):
        failure = subprocess.CompletedProcess([], 1, KEY, KEY)
        with patch.object(subprocess, "run", return_value=failure):
            with self.assertRaises(RuntimeError) as caught:
                qdrant.invoke("docker", ["inspect"])
            self.assertNotIn(KEY, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
