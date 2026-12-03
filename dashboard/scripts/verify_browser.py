"""Verify browser media uploads and live inspection with an isolated Chrome profile."""

import argparse
import base64
import json
import subprocess
import tempfile
import time
from pathlib import Path

import httpx
from websockets.sync.client import connect


class ChromeTab:
    def __init__(self, socket):
        self.socket=socket
        self.sequence=0
        self.errors=[]

    def command(self, method, **params):
        self.sequence+=1
        self.socket.send(json.dumps({"id":self.sequence,"method":method,"params":params}))
        while True:
            packet=json.loads(self.socket.recv(timeout=15))
            if packet.get("method")=="Runtime.exceptionThrown":
                self.errors.append(packet["params"]["exceptionDetails"].get("text"))
            if packet.get("id")==self.sequence:
                if "error" in packet: raise RuntimeError(packet["error"])
                return packet.get("result",{})

    def js(self, expression):
        reply=self.command("Runtime.evaluate",expression=expression,returnByValue=True,awaitPromise=True)
        if detail:=reply.get("exceptionDetails"):
            raise RuntimeError(detail.get("exception",{}).get("description",detail.get("text")))
        return reply.get("result",{}).get("value")

    def wait(self, expression, timeout=18):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            if self.js(expression): return
            time.sleep(.2)
        raise AssertionError(f"{expression}\n{self.js('document.body?.innerText')}")

    def click(self, text):
        token=json.dumps(text)
        script=f"""[...document.querySelectorAll('button')].find(b =>
            (b.textContent.trim() === {token} || b.getAttribute('aria-label') === {token}) && !b.disabled)"""
        self.wait(f"Boolean({script})")
        self.js(f"({script}).click()")

    def upload(self, path):
        tree=self.command("DOM.getDocument")
        element=self.command("DOM.querySelector",nodeId=tree["root"]["nodeId"],selector="input[type=file]")
        self.command("DOM.setFileInputFiles",nodeId=element["nodeId"],files=[str(path.resolve())])
        self.click("Start inspection")


def verify(tab, args, fixtures):
    tab.command("Runtime.enable")
    tab.command("Page.navigate",url=args.base)
    tab.wait("!!document.querySelector('#confidence')")
    if args.physical_probe:
        probe=tab.js("""(async () => {
            try {
                const stream=await navigator.mediaDevices.getUserMedia({video:true,audio:false});
                const tracks=stream.getVideoTracks();
                tracks.forEach(track=>track.stop());
                return {opened:tracks.length>0,released:tracks.every(track=>track.readyState==='ended')};
            } catch(error) {
                return {opened:false,error:error.name,message:error.message};
            }
        })()""")
        return {"physical_camera_access":probe}

    tab.wait(f"document.querySelector('#confidence').valueAsNumber==={fixtures['confidence']}")
    if args.garment_job:
        tab.wait("!!document.querySelector('.thread-review-setting input')")
        tab.click("Reports")
        identifier=json.dumps(args.garment_job[:8])
        click=f"[...document.querySelectorAll('tbody tr')].find(row=>row.innerText.includes({identifier}))?.querySelector('button')"
        tab.wait(f"!!({click})")
        tab.js(f"({click}).click()")
        tab.wait("!!document.querySelector('.thread-review-results li')")
        tab.wait("document.querySelector('img.result-media')?.complete && document.querySelector('img.result-media').naturalWidth>0")
        assert "Review required" in tab.js("document.body.innerText")
        findings=tab.js("[...document.querySelectorAll('.thread-review-results li')].map(item => item.innerText)")
        tab.command("Emulation.setDeviceMetricsOverride",width=1440,height=1400,deviceScaleFactor=1,mobile=False)
        capture=tab.command("Page.captureScreenshot",format="png",captureBeyondViewport=True)
        (args.output/"browser-garment-review.png").write_bytes(base64.b64decode(capture["data"]))
        assert not tab.errors,tab.errors
        return {"job":args.garment_job,"findings":findings,"review_required":True}
    tab.js("document.querySelector('.thread-review-setting input:checked')?.click()")
    tab.upload(Path(fixtures["photo"]))
    tab.wait("document.querySelector('.result-media')?.complete && document.querySelector('.result-media').naturalWidth>0 && !!document.querySelector('.assessment-line')")
    tab.click("Show original")
    tab.wait("document.querySelector('img.result-media')?.getAttribute('src')?.endsWith('/files/preview')")
    tab.click("Show annotations")
    tab.wait("document.querySelector('img.result-media')?.complete && document.querySelector('img.result-media').naturalWidth>0")
    tab.wait("document.body.innerText.includes('Detection coordinates and confidence')")
    tab.wait("[...document.querySelectorAll('.downloads a')].some(link=>link.textContent.includes('CSV'))")
    if fixtures.get("experimental"):
        tab.wait("document.body.innerText.includes('Combined V2 experimental demonstration')")
        tab.wait("document.querySelector('.assessment-line')?.innerText.includes('Review required')")
        tab.js("[...document.querySelectorAll('details')].find(d=>d.textContent.includes('Detection coordinates and confidence')).open=true")
        tab.command("Emulation.setDeviceMetricsOverride",width=1440,height=1400,deviceScaleFactor=1,mobile=False)
        capture=tab.command("Page.captureScreenshot",format="png",captureBeyondViewport=False)
        (args.output/"browser-photo-inspection.png").write_bytes(base64.b64decode(capture["data"]))

    tab.click("Video")
    tab.upload(Path(fixtures["video"]))
    tab.wait("document.querySelector('video.result-media')?.getAttribute('src')?.endsWith('/files/video') && document.querySelector('video.result-media').readyState>=2 && !!document.querySelector('.frame-browser')")
    tab.js("document.querySelector('.frame-browser').open = true")
    tab.wait("document.querySelector('.frame-browser tbody tr') !== null")
    tab.js("document.querySelector('.frame-browser tbody tr:nth-child(3) button').click()")
    tab.wait("document.querySelector('video.result-media').currentTime>=.19")
    tab.js("""(async () => {
        const video=document.querySelector('video.result-media');
        video.muted=true;
        await video.play();
        return true;
    })()""")
    tab.wait("document.querySelector('video.result-media').currentTime>.24")
    tab.js("document.querySelector('video.result-media').pause()")

    tab.click("Reports")
    expected_assessment="Review required" if fixtures.get("experimental") else "Defects flagged"
    tab.wait(f"document.body.innerText.includes({json.dumps(expected_assessment)}) && !!document.querySelector('tbody tr')")
    tab.click("Dashboard")
    tab.wait("document.body.innerText.includes('Defect distribution') && !!document.querySelector('.distribution')")
    tab.click("Model performance")
    tab.wait(f"document.body.innerText.includes('{fixtures['map50']:.2%}') && !!document.querySelector('.confusion')")
    if fixtures.get("experimental"):
        tab.wait("document.body.innerText.includes('Validation confidence sweep') && !!document.querySelector('a[href=\"/api/model/report\"]')")
    tab.wait("document.body.innerText.includes('Defect-free assessment')")
    tab.command("Emulation.setDeviceMetricsOverride",width=1440,height=1050,deviceScaleFactor=1,mobile=False)
    capture=tab.command("Page.captureScreenshot",format="png",captureBeyondViewport=False)
    (args.output/"browser-model-performance.png").write_bytes(base64.b64decode(capture["data"]))
    tab.command("Emulation.setDeviceMetricsOverride",width=390,height=844,deviceScaleFactor=1,mobile=True)
    tab.wait("document.documentElement.scrollWidth<=document.documentElement.clientWidth+1")
    tab.command("Emulation.clearDeviceMetricsOverride")

    tab.click("Inspect")
    tab.click("Camera")
    tab.click("Start live inspection")
    tab.wait("document.querySelector('.camera-output')?.complete && document.querySelector('.camera-output').naturalWidth>0")
    tab.wait("document.body.innerText.includes('ESTIMATED UNIQUE DEFECTS')")
    tab.js("window.qaTracks=document.querySelector('.live-preview').srcObject.getTracks(); true")
    tab.click("Stop live inspection")
    tab.wait("window.qaTracks.length>0 && window.qaTracks.every(t=>t.readyState==='ended')")
    tab.wait("document.body.innerText.toLowerCase().includes('cancelled') && !!document.querySelector('.assessment-line')")
    assert not tab.errors,tab.errors
    return {"photo_upload":True,"original_and_annotation":True,"video_playback_and_seek":True,
            "frame_pagination":True,"reports_and_dashboard":True,"model_performance":True,"mobile_no_page_overflow":True,
            "live_capture_and_release":True,"webcam_source":"Recorded real fabric through Chrome's controlled video capture"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--chrome",type=Path,default=Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"))
    parser.add_argument("--base",default="http://127.0.0.1:8000")
    parser.add_argument("--physical-probe",action="store_true")
    parser.add_argument("--garment-job")
    args=parser.parse_args()
    args.output=args.output.resolve()
    evidence=json.loads((args.output/"release-verification.json").read_text())
    fixtures={**evidence["browser_fixtures"],"confidence":evidence["confidence"]}
    with httpx.Client(trust_env=False,timeout=5) as client:
        evaluated=client.get(args.base+"/api/evaluation").raise_for_status().json()["test"]
        if evaluated["checkpoint_sha256"]!=evidence["checkpoint"]:
            raise ValueError("Browser verification and service checkpoints differ.")
        fixtures["map50"]=evaluated["metrics"]["mAP50"]
        fixtures["experimental"]=client.get(args.base+"/api/status").raise_for_status().json().get("experimental",False)
    profile=Path(tempfile.mkdtemp(prefix="chrome-",dir=args.output))
    flags=["--use-fake-ui-for-media-stream"]
    if not args.physical_probe:
        flags.extend(["--use-fake-device-for-media-stream",f"--use-file-for-fake-video-capture={fixtures['webcam']}"])
    with (profile/"chrome.log").open("wb") as logs:
        process=subprocess.Popen([
            str(args.chrome),"--headless","--disable-gpu","--disable-background-networking",
            "--disable-component-update","--no-first-run","--no-default-browser-check",
            f"--user-data-dir={profile}","--remote-debugging-port=0",*flags,"about:blank",
        ],stdout=logs,stderr=logs,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            port_file=profile/"DevToolsActivePort"
            with httpx.Client(trust_env=False,timeout=3) as client:
                for _ in range(100):
                    if process.poll() is not None:
                        raise RuntimeError((profile/"chrome.log").read_text(errors="replace"))
                    try:
                        port=port_file.read_text().splitlines()[0]
                        pages=client.get(f"http://127.0.0.1:{port}/json/list").raise_for_status().json()
                        target=next(item["webSocketDebuggerUrl"] for item in pages if item["type"]=="page")
                        break
                    except (OSError,httpx.HTTPError,StopIteration,IndexError):
                        time.sleep(.2)
                else:
                    raise TimeoutError("Chrome DevTools did not become available.")
            with connect(target,open_timeout=5,proxy=None,max_size=8*1024*1024) as connection:
                tab=ChromeTab(connection)
                result=verify(tab,args,fixtures)
                try: tab.command("Browser.close")
                except Exception: pass
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
    filename="browser-garment-review.json" if args.garment_job else "physical-camera-verification.json" if args.physical_probe else "browser-verification.json"
    (args.output/filename).write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
