"""The wake page (deploy/wake/lambda_function.py), run against a fake EC2 client instead of boto3."""
import base64
import hashlib
import importlib.util
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import urlencode

LAMBDA = Path(__file__).resolve().parent.parent / "deploy" / "wake" / "lambda_function.py"
PASSWORD = "foin-2026"
SETTINGS = {"INSTANCE_ID": "i-0abc", "APP_URL": "https://maferme.duckdns.org",
            "PASSWORD_SHA256": hashlib.sha256(PASSWORD.encode()).hexdigest(),
            "NORMAL_TYPE": "t4g.small", "BOOST_TYPE": "c7g.2xlarge"}


class Ec2:
    """The calls the wake page makes, on one instance whose state and type they change."""

    def __init__(self, state: str, kind: str, ip: str | None = None):
        self.state, self.kind, self.ip = state, kind, ip
        self.calls = []
        self.refusal = None

    def describe_instances(self, InstanceIds):
        instance = {"InstanceId": InstanceIds[0], "State": {"Name": self.state}, "InstanceType": self.kind}
        if self.ip:
            instance["PublicIpAddress"] = self.ip
        return {"Reservations": [{"Instances": [instance]}]}

    def modify_instance_attribute(self, InstanceId, InstanceType):
        assert self.state == "stopped", "EC2 only changes the type of a stopped instance"
        self.calls.append(("type", InstanceType["Value"]))
        self.kind = InstanceType["Value"]

    def start_instances(self, InstanceIds):
        if self.refusal:
            raise self.refusal
        self.calls.append(("start", self.kind))
        self.state = "pending"

    def stop_instances(self, InstanceIds):
        self.calls.append(("stop", self.kind))
        self.state = "stopping"

    def get_waiter(self, name):
        def wait(InstanceIds, WaiterConfig):
            self.calls.append(("wait", name))
            self.state = "stopped"
        return types.SimpleNamespace(wait=wait)


class WakeTest(unittest.TestCase):
    def load(self, state: str, kind: str = "t4g.small", ip: str | None = None):
        self.ec2 = Ec2(state, kind, ip)
        boto3 = types.ModuleType("boto3")
        boto3.client = lambda service: self.ec2
        with patch.dict(sys.modules, {"boto3": boto3}), patch.dict(os.environ, SETTINGS):
            spec = importlib.util.spec_from_file_location("lambda_function", LAMBDA)
            self.wake = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.wake)
        sleep = patch.object(self.wake.time, "sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def call(self, method: str = "GET", query: dict | None = None, fields: dict | None = None,
             cookies: list[str] | None = None) -> dict:
        event = {"requestContext": {"http": {"method": method}}, "queryStringParameters": query,
                 "cookies": cookies}
        if fields is not None:
            event.update(body=base64.b64encode(urlencode(fields).encode()).decode(), isBase64Encoded=True)
        return self.wake.handler(event, None)

    def api(self, **fields) -> tuple[int, dict]:
        response = self.call("POST", {"api": "1"}, fields)
        self.assertEqual(response["headers"]["Access-Control-Allow-Origin"], SETTINGS["APP_URL"])
        return response["statusCode"], json.loads(response["body"])

    def test_the_api_starts_a_stopped_server_in_normal_mode_by_default(self):
        self.load("stopped")
        status, reply = self.api(password=PASSWORD)
        self.assertEqual(status, 200)
        self.assertEqual(reply, {"state": "pending", "type": "t4g.small", "mode": "normal", "token": self.wake.TOKEN})
        self.assertEqual(self.ec2.calls, [("start", "t4g.small")])

    def test_boost_mode_sets_the_powerful_type_before_starting(self):
        self.load("stopped")
        status, reply = self.api(token=self.wake.TOKEN, mode="boost")
        self.assertEqual((status, reply["state"], reply["type"], reply["mode"]), (200, "pending", "c7g.2xlarge", "boost"))
        self.assertEqual(self.ec2.calls, [("type", "c7g.2xlarge"), ("start", "c7g.2xlarge")])

    def test_a_normal_start_reverts_a_boosted_server(self):
        self.load("stopped", "c7g.2xlarge")
        status, reply = self.api(token=self.wake.TOKEN)
        self.assertEqual((status, reply["type"], reply["mode"]), (200, "t4g.small", "normal"))
        self.assertEqual(self.ec2.calls, [("type", "t4g.small"), ("start", "t4g.small")])

    def test_restart_switches_a_running_server_to_the_requested_mode(self):
        self.load("running", ip="15.1.2.3")
        status, reply = self.api(token=self.wake.TOKEN, mode="boost", restart="1")
        self.assertEqual((status, reply["state"], reply["type"], reply["mode"]), (200, "pending", "c7g.2xlarge", "boost"))
        self.assertEqual(self.ec2.calls, [("stop", "t4g.small"), ("wait", "instance_stopped"),
                                          ("type", "c7g.2xlarge"), ("start", "c7g.2xlarge")])

        self.load("running", "c7g.2xlarge", ip="15.1.2.3")
        status, reply = self.api(token=self.wake.TOKEN, mode="normal", restart="1")
        self.assertEqual((reply["type"], reply["mode"]), ("t4g.small", "normal"))
        self.assertEqual(self.ec2.calls[-1], ("start", "t4g.small"))

    def test_a_running_server_is_only_restarted_when_asked_and_in_another_mode(self):
        self.load("running", ip="15.1.2.3")
        status, reply = self.api(token=self.wake.TOKEN, mode="boost")
        self.assertEqual((status, reply["state"], reply["type"], reply["mode"]), (200, "running", "t4g.small", "normal"))
        status, reply = self.api(token=self.wake.TOKEN, mode="normal", restart="1")
        self.assertEqual((status, reply["state"]), (200, "running"))
        self.assertEqual(self.ec2.calls, [])

    def test_the_api_refuses_wrong_passwords_unknown_modes_and_gets(self):
        self.load("stopped")
        self.assertEqual(self.api(password="paille", mode="boost"), (401, {"error": "Mot de passe incorrect."}))
        self.assertEqual(self.api(token="0" * 64)[0], 401)
        self.assertEqual(self.api(token=self.wake.TOKEN, mode="turbo")[0], 400)
        self.assertEqual(self.call("GET", {"api": "1"})["statusCode"], 405)
        self.assertEqual(self.ec2.calls, [])

    def test_a_refused_start_explains_itself(self):
        self.load("stopped")
        self.ec2.refusal = Exception("no capacity")
        self.ec2.refusal.response = {"Error": {"Code": "InsufficientInstanceCapacity"}}
        with self.assertLogs(level="WARNING"):
            status, reply = self.api(token=self.wake.TOKEN, mode="boost")
        self.assertEqual(status, 503)
        self.assertIn("mode normal", reply["error"])

    def test_readiness_waits_until_the_name_gives_the_new_address(self):
        self.load("running", ip="15.1.2.3")
        signed = [f"{self.wake.COOKIE}={self.wake.TOKEN}"]
        answer = MagicMock(status=200)
        answer.__enter__.return_value = answer
        with patch.object(self.wake.socket, "gethostbyname", return_value="15.9.9.9"), \
                patch.object(self.wake.urllib.request, "urlopen", return_value=answer) as urlopen:
            status = json.loads(self.call(query={"status": "1"}, cookies=signed)["body"])
            self.assertEqual(status, {"state": "running", "type": "t4g.small", "ready": False})
            urlopen.assert_not_called()
            self.assertIn("Comptez environ une minute", self.call(cookies=signed)["body"])
        with patch.object(self.wake.socket, "gethostbyname", return_value="15.1.2.3"), \
                patch.object(self.wake.urllib.request, "urlopen", return_value=answer):
            self.assertTrue(json.loads(self.call(query={"status": "1"}, cookies=signed)["body"])["ready"])
            redirect = self.call()
        self.assertEqual((redirect["statusCode"], redirect["headers"]["Location"]), (303, SETTINGS["APP_URL"]))
        self.assertEqual(self.call(query={"status": "1"})["statusCode"], 401)

    def test_the_page_asks_for_the_password_and_offers_both_modes(self):
        self.load("stopped", "c7g.2xlarge")
        form = self.call()
        self.assertEqual(form["statusCode"], 200)
        self.assertIn('type="password"', form["body"])
        self.assertIn('value="boost"', form["body"])
        self.assertIn("Démarrer en mode puissant", form["body"])

        wrong = self.call("POST", fields={"password": "paille", "mode": "boost"})
        self.assertEqual((wrong["statusCode"], wrong["cookies"]), (401, []))
        self.assertEqual(self.ec2.calls, [])

        started = self.call("POST", fields={"password": PASSWORD, "mode": "boost"})
        self.assertEqual(started["cookies"][0].split(";")[0], f"{self.wake.COOKIE}={self.wake.TOKEN}")
        self.assertIn("Mode puissant", started["body"])
        self.assertEqual(self.ec2.calls, [("start", "c7g.2xlarge")])

    def test_the_page_starts_a_boosted_server_in_normal_mode_for_signed_users(self):
        self.load("stopped", "c7g.2xlarge")
        signed = [f"{self.wake.COOKIE}={self.wake.TOKEN}"]
        self.assertNotIn('type="password"', self.call(cookies=signed)["body"])
        started = self.call("POST", fields={"mode": "normal"}, cookies=signed)
        self.assertEqual(started["statusCode"], 200)
        self.assertNotIn("Mode puissant", started["body"])
        self.assertEqual(self.ec2.calls, [("type", "t4g.small"), ("start", "t4g.small")])


if __name__ == "__main__":
    unittest.main()
