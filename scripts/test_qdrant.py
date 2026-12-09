import contextlib
import io
import json
import os
import subprocess
import unittest
from unittest.mock import patch

import qdrant


KEY = "test-only-key-for-local-fixtures-1234567890"


def safe_container():
    return {"Config": {"Labels": {qdrant.LABEL: "1"}, "Image": qdrant.IMAGE,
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

    def test_refuses_missing_key_before_engine_access(self):
        with patch.dict(os.environ, {"QDRANT_API_KEY": ""}), patch.object(qdrant, "invoke") as call:
            with self.assertRaises(RuntimeError):
                qdrant.start("docker")
            call.assert_not_called()

    def test_refuses_unsafe_existing_container(self):
        changes = [lambda x: x["Config"].update(Env=[]),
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
        info["Ports"] = info["HostConfig"].pop("PortBindings")
        qdrant.validate_existing(info, KEY)
        info["Ports"]["6334/tcp"][0]["HostIp"] = "0.0.0.0"
        with self.assertRaises(RuntimeError):
            qdrant.validate_existing(info, KEY)

    def test_safe_existing_container_can_restart(self):
        with patch.dict(os.environ, {"QDRANT_API_KEY": KEY}), patch.object(qdrant, "invoke", side_effect=[json.dumps({"Names": qdrant.NAME}), json.dumps([safe_container()]), ""]) as call:
            with contextlib.redirect_stdout(io.StringIO()):
                qdrant.start("docker")
            self.assertEqual(call.call_args.args[1], ["start", qdrant.NAME])

    def test_stop_preserves_volume_and_rejects_unmanaged_containers(self):
        with patch.object(qdrant, "inspect_existing", return_value=safe_container()), patch.object(qdrant, "invoke") as call:
            with contextlib.redirect_stdout(io.StringIO()):
                qdrant.stop("docker")
            self.assertEqual(call.call_args.args[1], ["rm", "--force", qdrant.NAME])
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
