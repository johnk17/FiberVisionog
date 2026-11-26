"""Exercise the running service with labeled fabric photos and real model output."""

import argparse
import io
import json
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import av
import cv2
import httpx
import numpy as np
from PIL import Image, ImageOps
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from training.assess import pairwise_iou, small_low_contrast
from training.fit import write_json


def matching(result, labels, width, height):
    if not result:
        return []
    ground=np.asarray([[(x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height]
                       for _,x,y,w,h in labels],dtype=float).reshape(-1,4)
    boxes=np.asarray([row["box"] for row in result])
    overlaps=pairwise_iou(ground,boxes)
    candidates=[(overlaps[i,j],i,j) for i,j in zip(*np.where(overlaps>=.5))
                if int(labels[i][0])==result[j]["class_id"]]
    truth, predictions=set(),set()
    for _,i,j in sorted(candidates,reverse=True):
        if i not in truth and j not in predictions:
            truth.add(i)
            predictions.add(j)
    return sorted(truth)


def box_labels(path):
    labels = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        class_id, *coordinates = map(float, line.split())
        if len(coordinates) == 4:
            labels.append([class_id, *coordinates])
        else:
            xs, ys = coordinates[::2], coordinates[1::2]
            left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
            labels.append([class_id, (left+right)/2, (top+bottom)/2, right-left, bottom-top])
    return labels


def choose_fixtures(checkpoint, dataset, settings):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(3)

    model=YOLO(str(checkpoint))
    images=dataset/"test/images"
    selection={}
    strongest = defaultdict(lambda: -1)
    for prediction in model.predict(str(images),stream=True,device="cpu",imgsz=settings["imgsz"],
                                    conf=settings["confidence"],iou=settings["nms_iou"],verbose=False):
        path=Path(prediction.path)
        labels=box_labels(dataset/"test/labels"/f"{path.stem}.txt")
        result=[{"class_id":int(row[5]),"box":row[:4]} for row in prediction.boxes.data.tolist()]
        height,width=prediction.orig_shape
        matched=matching(result,labels,width,height)
        for class_id in sorted({int(label[0]) for label in labels}):
            correct = sum(int(labels[index][0]) == class_id for index in matched)
            if correct > strongest[class_id]:
                strongest[class_id] = correct
                selection[f"held_out_{model.names[class_id]}"] = (path, labels, matched)
        if not labels:
            selection.setdefault("verified_clean",(path,labels,[]))
        if len(labels)>=2:
            selection.setdefault("multiple_annotations",(path,labels,matched))
        if matched:
            selection.setdefault("localized_defect",(path,labels,matched))
            if len(matched)>=2: selection.setdefault("multiple_defects",(path,labels,matched))
            regions=np.asarray([[(x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height]
                                for _,x,y,w,h in labels])
            gray=cv2.cvtColor(prediction.orig_img,cv2.COLOR_BGR2GRAY)
            small,low=small_low_contrast(gray,regions,settings["imgsz"])
            if any(small[index] for index in matched): selection.setdefault("small_defect",(path,labels,matched))
            if any(low[index] for index in matched): selection.setdefault("low_contrast",(path,labels,matched))
        if all(strongest[index]>0 for index in model.names) and {
            "verified_clean", "multiple_defects", "small_defect", "low_contrast"
        } <= selection.keys():
            break
    return selection


def video_fixture(source, destination, camera_yuv):
    with Image.open(source) as original:
        image=ImageOps.exif_transpose(original).convert("RGB")
    image.thumbnail((640,640))
    width,height=(image.width//2*2,image.height//2*2)
    image=image.resize((width,height))
    with av.open(str(destination),"w") as output:
        stream=output.add_stream("libx264",rate=10)
        stream.width,stream.height=width,height
        stream.pix_fmt="yuv420p"
        for index in range(15):
            frame=av.VideoFrame.from_image(image)
            frame.pts=index
            frame.time_base=Fraction(1,10)
            for packet in stream.encode(frame): output.mux(packet)
        for packet in stream.encode(): output.mux(packet)
    yuv=av.VideoFrame.from_image(image).reformat(format="yuv420p").to_ndarray()
    with camera_yuv.open("wb") as stream:
        stream.write(f"YUV4MPEG2 W{width} H{height} F10:1 Ip A1:1 C420jpeg\n".encode())
        for _ in range(15):
            stream.write(b"FRAME\n")
            stream.write(yuv.tobytes())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--user-photo",type=Path)
    parser.add_argument("--mask-photo",type=Path,help="A held-out image expected to produce a real contour in all three modes.")
    parser.add_argument("--base",default="http://127.0.0.1:8000")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    run=args.run.resolve()
    dataset=args.dataset.resolve()
    lineage=json.loads((run/"lineage.json").read_text())
    settings=json.loads((run/"frozen-settings.json").read_text())
    verified=choose_fixtures(run/lineage["checkpoint"],dataset,settings)
    assert "localized_defect" in verified, verified.keys()
    cases={key:path for key,(path,_,_) in verified.items()}
    if args.user_photo: cases["reported_photo"]=args.user_photo
    if args.mask_photo: cases["mask_check"]=args.mask_photo
    photo_for_video=args.mask_photo or cases.get("multiple_defects",cases["localized_defect"])
    video=args.output/"fabric-motion-check.mp4"
    camera_yuv=args.output/"fabric-webcam-check.y4m"
    video_fixture(photo_for_video,video,camera_yuv)
    with Image.open(photo_for_video) as original:
        image=ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((640,640))
        buffer=io.BytesIO()
        image.save(buffer,format="JPEG",quality=95)
        jpeg=buffer.getvalue()

    evidence={"checkpoint":lineage["checkpoint_sha256"],"confidence":settings["confidence"],"photos":{},
              "verified_clean_available":"verified_clean" in verified,
              "dataset":str(dataset),"browser_fixtures":{"photo":str(photo_for_video),"video":str(video.resolve()),"webcam":str(camera_yuv.resolve())}}
    with httpx.Client(base_url=args.base,transport=httpx.HTTPTransport(retries=1),timeout=20,trust_env=False) as client:
        def get(route):
            return client.get(route).raise_for_status()

        def wait(job_id):
            for _ in range(200):
                job=get(f"/api/jobs/{job_id}").json()
                if job["state"] not in ("queued","running"):
                    return job
                time.sleep(.2)
            raise TimeoutError(job_id)

        def upload(name,data,kind):
            result=client.post("/api/inspect",files={"file":(name,data)},data={"kind":kind,"review_threads":"false"}).raise_for_status()
            assert result.status_code==202
            return wait(result.json()["id"])

        status=get("/api/status").json()
        assert status["model_ready"] and status["checkpoint_sha256"]==lineage["checkpoint_sha256"],status
        assert status["classes"]==lineage["class_names"]
        assert "FabricVision" in get("/").text
        assert get("/api/evaluation").json()["test"]["checkpoint_sha256"]==lineage["checkpoint_sha256"]
        with Image.open(io.BytesIO(get("/api/model/report").content)) as plot:
            assert plot.format=="PNG"
            plot.verify()
        jobs={}
        for name,path in cases.items():
            if path in jobs:
                job=jobs[path]
            else:
                filename=path.name if path.suffix else "reported-fabric.png"
                job=upload(filename,path.read_bytes(),"photo")
                assert job["state"]=="completed",job
                route=f"/api/jobs/{job['id']}/files"
                for artifact in ("preview","image"):
                    with Image.open(io.BytesIO(get(f"{route}/{artifact}").content)) as image:
                        assert image.format=="JPEG"
                        image.verify()
                assert get(f"{route}/json").json()["checkpoint_sha256"]==lineage["checkpoint_sha256"]
                assert "Defect category" in get(f"{route}/csv").text
                jobs[path]=job
            result=job["result"]
            row={"id":job["id"],"detections":len(result["detections"]),"assessment":job["summary"]["status"],
                 "source":str(path),"annotation_url":f"{args.base}/api/jobs/{job['id']}/files/image"}
            if name in verified:
                labels=verified[name][1]
                row["labeled"]=len(labels)
                row["matched"]=len(matching(result["detections"],labels,result["width"],result["height"]))
                if name=="multiple_defects": assert row["matched"]>=2,row
                if name=="localized_defect": assert row["matched"]>=1,row
            if name=="mask_check":
                row["masked_detections"]=sum(bool(d.get("polygons")) for d in result["detections"])
                assert row["masked_detections"] and job["summary"]["segmented_coverage_fraction"]>0,row
            evidence["photos"][name]=row

        movie=upload(video.name,video.read_bytes(),"video")
        assert movie["state"]=="completed" and movie["result"]["frame_count"]==15,movie
        prefix=f"/api/jobs/{movie['id']}"
        page=get(prefix+"/frames?offset=1&limit=3").json()
        assert page["total"]==15 and len(page["frames"])==3
        if args.mask_photo:
            assert any(row.get("geometry")=="mask" for frame in page["frames"] for row in frame["detections"])
        download=get(prefix+"/files/video")
        with av.open(io.BytesIO(download.content)) as decoded:
            assert sum(1 for _ in decoded.decode(video=0))==15
        tracks=movie["result"]["tracking"]
        assert tracks["raw_detections"]>tracks["unique_defects"]>0,tracks
        evidence["video"]={"id":movie["id"],"frames":15,**tracks}

        socket=args.base.replace("http","ws",1)+"/api/camera"
        with connect(socket,origin=args.base,proxy=None,open_timeout=10) as live:
            camera=json.loads(live.recv(timeout=10))["job_id"]
            for _ in range(4):
                live.send(jpeg)
                frame=json.loads(live.recv(timeout=10))
                assert frame["type"]=="frame" and frame["jpeg"]
            live.send("stop")
            try: live.recv(timeout=10)
            except ConnectionClosed: pass
        captured=wait(camera)
        assert captured["state"]=="cancelled" and captured["result"]["counters"]["processed"]==4
        if args.mask_photo:
            assert any(row.get("geometry")=="mask" for row in captured["result"]["detections"])
        tracks=captured["result"]["tracking"]
        assert tracks["raw_detections"]>tracks["unique_defects"]>0,tracks
        evidence["webcam_protocol"]={"id":camera,"frames":4,**tracks,"source":"Recorded real fabric photos"}
        for name, size, quality in (("small-fabric.jpg", (97, 73), 75), ("low-quality-fabric.jpg", (431, 307), 10)):
            with Image.open(photo_for_video) as source:
                buffer=io.BytesIO()
                source.convert("RGB").resize(size).save(buffer,format="JPEG",quality=quality)
            degraded=upload(name,buffer.getvalue(),"photo")
            assert degraded["state"]=="completed",degraded
            result=degraded["result"]
            assert (result["width"],result["height"])==size,result
            assert all(0<=row["box"][0]<row["box"][2]<=size[0] and 0<=row["box"][1]<row["box"][3]<=size[1]
                       for row in result["detections"]),result
            evidence["photos"][name]={"id":degraded["id"],"detections":len(result["detections"]),"size":size}
        for filename, content in (("unsupported.txt", b"plain text"), ("corrupt.jpg", b"\xff\xd8\xff\xe0bad")):
            invalid=upload(filename,content,"photo")
            assert invalid["state"]=="failed" and not invalid["result"],invalid
            assert "supported photo" in invalid["error"],invalid
            evidence.setdefault("invalid_files", {})[filename]={"id":invalid["id"],"error":invalid["error"]}
        assert not get("/api/status").json()["busy"]
        details=get("/api/history").json()
        assert all(job_id in {row["id"] for row in details} for job_id in (movie["id"],camera,invalid["id"]))
        evidence["overview"]=get("/api/overview").json()
    write_json(args.output/"release-verification.json",evidence)
    print(json.dumps(evidence,indent=2))


if __name__=="__main__":
    main()
