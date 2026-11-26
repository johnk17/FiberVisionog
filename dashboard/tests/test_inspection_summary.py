import json

from backend import reporting
from backend.reporting import photo_summary, union_area
from backend.tracking import DefectTracker


def test_footprint_counts_overlapping_pixels_once():
    assert union_area([[0,0,10,10],[5,5,15,15]])==175


def test_photo_assessment_distinguishes_review_from_validated_clearance():
    assert photo_summary([],80,80,.2,False)['status']=='review'
    assert photo_summary([],80,80,.2,True)['status']=='defect_free'
    items=[{'class_name':'Cut','confidence':.20,'box':[5,8,15,29]}]
    assert photo_summary(items,80,80,.3,False)['status']=='review'
    assert photo_summary(items,80,80,.2,False)['status']=='defective'


def test_tracker_preserves_nearby_distinct_defects_and_reuses_ids():
    def frame(shift):
        return [{'class_id':0,'class_name':'Cut','confidence':.7,'box':[x+shift,20,x+shift+20,40]} for x in (15,65)]
    tracker=DefectTracker()
    for index in range(10):
        boxes=frame(index)
        tracker.update(boxes,index/10)
        assert [box['track_id'] for box in boxes]==[1,2]
    summary=tracker.summary(.2)
    assert summary['class_counts']=={'Cut':2} and summary['raw_detections']==20
    tracker.update(frame(20),3.)
    assert tracker.summary(.2)['unique_defects']==4


def test_grading_uses_the_configured_footprint_and_count(tmp_path,monkeypatch):
    rules=tmp_path/'rules.json'
    rules.write_text(json.dumps({'name':'Example','grades':[
        {'name':'B','status':'defective','max_defects':1,'max_box_footprint_fraction':.02},
        {'name':'C','status':'defective'},
    ]}))
    monkeypatch.setattr(reporting,'GRADE_RULES',rules)
    item={'class_name':'Cut','confidence':.7,'box':[5,5,10,10]}
    assert photo_summary([item],80,80,.2,False)['grade']['name']=='B'
    item['box']=[5,5,55,55]
    assert photo_summary([item],80,80,.2,False)['grade']['name']=='C'
    assert photo_summary([],80,80,.2,False)['grade'] is None
