import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from server import APIError, Lab, LocalServer, SEED_ID

PIPELINE = Path(os.environ.get("LAB_TEST_PIPELINE", BASE / "pipeline")).resolve()


class LabTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.lab = Lab(self.scratch.name, PIPELINE)
        self.addCleanup(lambda: self.lab.close())
        self.params = {"target_w0":[.04,.12],"max_g_s":.5,"batch":2,"rounds":1}

    def test_seed_notes_and_relaunch(self):
        state = self.lab.state()
        ref, = state["runs"]
        self.assertEqual(ref["id"],SEED_ID)
        self.assertEqual(ref["status"],"completed")
        self.assertEqual(len(ref["candidates"]),ref["results"]["checked"])
        self.assertEqual(ref["results"]["passed"],len(ref["results"]["next_order_queue"]))
        note = self.lab.suggestion({"run_id":SEED_ID,"stage_id":"flux","text":" Recheck the measured coupling. "})
        self.lab.disposition(note["id"],{"status":"reviewed"})
        self.lab.close()
        self.lab = Lab(self.scratch.name, PIPELINE)
        final, = self.lab.state()["suggestions"]
        self.assertEqual(final["text"],"Recheck the measured coupling.")
        self.assertEqual(final["status"],"reviewed")
        self.assertEqual(final["stage_id"],"flux")
        self.assertEqual(self.lab.state()["runs"][0],ref)

    def test_whole_run_feedback(self):
        item = self.lab.suggestion({"run_id":SEED_ID,"stage_id":"run","text":"Review the control group."})
        self.assertEqual(item["stage_id"],"run")
        self.assertEqual(self.lab.state()["suggestions"][0]["run_id"],SEED_ID)

    def test_real_background_pipeline(self):
        started = self.lab.start(self.params)
        self.lab.worker.join(45)
        self.assertFalse(self.lab.worker.is_alive())
        run = self.lab.state()["runs"][0]
        self.assertEqual(run["id"],started["id"])
        self.assertEqual(run["status"],"completed",run.get("error"))
        self.assertEqual(run["results"]["checked"],len(run["candidates"]))
        self.assertGreater(run["results"]["checked"],0)
        self.assertEqual({e["stage_id"] for e in run["events"]}, {"geometry","proposal","flux","stability","review"})
        self.assertEqual(sum("candidate_id" in e and e["message"]=="Recorded candidate checks" for e in run["events"]),
                         run["results"]["checked"])
        self.assertTrue((self.lab.reports / (run["id"]+".json")).exists())

    def test_concurrency_and_error_recovery(self):
        start = threading.Event()
        release = threading.Event()
        def runner(spec, *, model, on_progress):
            start.set()
            release.wait(4)
            raise ValueError("diagnostic")
        self.lab.runner = runner
        self.lab.start(self.params)
        self.assertTrue(start.wait(3))
        with self.assertRaises(APIError) as exc:
            self.lab.start(self.params)
        self.assertEqual(exc.exception.status,409)
        release.set()
        self.lab.worker.join(5)
        self.assertEqual(self.lab.state()["runs"][0]["status"],"failed")
        with self.assertRaises(APIError):
            self.lab.start({**self.params, "target_w0":[.3,.1]})
        with self.assertRaises(APIError):
            self.lab.suggestion({"stage_id":"bogus","run_id":SEED_ID,"text":"x"})

    def test_http_boundaries(self):
        static = Path(self.scratch.name)/"static"
        static.mkdir()
        (static / "index.html").write_text("<title>Vacuum Lab</title>")
        server = LocalServer(0,self.lab,static)
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        def request(method,path,data=None,headers=None):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port,timeout=5)
            try:
                conn.request(method,path,body=json.dumps(data) if data is not None else None,
                             headers={"Content-Type":"application/json",**(headers or {})})
                response = conn.getresponse()
                return response.status,response.read()
            finally:
                conn.close()
        self.assertEqual(request("GET","/")[0],200)
        self.assertEqual(request("GET","/api/state")[0],200)
        self.assertEqual(request("GET","/api/runs/"+SEED_ID+"/report")[0],200)
        self.assertEqual(request("GET","/../.lab-data/lab.sqlite3")[0],404)
        self.assertEqual(request("GET","/api/state", headers={"Host":"unrelated.example"})[0],403)
        self.assertEqual(request("POST","/api/runs",self.params,{"Origin":"https://unrelated.example"})[0],403)
        self.assertEqual(request("POST","/api/runs",{**self.params,"rounds":False})[0],400)
        status,data = request("POST","/api/suggestions",{"run_id":SEED_ID,"stage_id":"geometry","text":"Inspect divisor masses."})
        self.assertEqual(status,201)
        note = json.loads(data)["id"]
        self.assertEqual(request("PATCH","/api/suggestions/"+note,{"status":"reviewed"})[0],200)


if __name__ == "__main__":
    unittest.main()
