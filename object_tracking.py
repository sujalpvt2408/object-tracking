import cv2
import sys

# Auto-detect a working camera index (tries 0 through 3)
cap = None
for cam_index in range(4):
    test = cv2.VideoCapture(cam_index)
    if test.isOpened():
        ret, _ = test.read()
        if ret:
            cap = test
            print(f"[INFO] Using camera index {cam_index}")
            break
        test.release()

if cap is None:
    print("[ERROR] No working camera found. Make sure your webcam is connected and not in use by another app.")
    sys.exit(1)



#* Tracker Types. More Info:- https://ehsangazar.com/object-tracking-with-opencv-fd18ccdd7369
#* Note: BOOSTING, TLD, MEDIANFLOW, and MOSSE were removed in OpenCV 4.5+

tracker_types = {
    'MIL':   cv2.TrackerMIL_create,
    'KCF':   cv2.TrackerKCF_create,
    'CSRT':  cv2.TrackerCSRT_create,    #* Slower but more accurate
}
#* To run below code please install:- pip install opencv-contrib-python
tracker = tracker_types['CSRT']()

#* This frame is used to select an object which is going to be tracked.
success,img = cap.read()
bbox = cv2.selectROI('Tracking',img,False)
tracker.init(img,bbox)

while True:
    timer = cv2.getTickCount()
    success,img = cap.read()

    success,bbox = tracker.update(img)
    if success:
        x,y,w,h = int(bbox[0]),int(bbox[1]),int(bbox[2]),int(bbox[3])
        cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),4)
    else:
        cv2.putText(img,'Object Lost',(75,75),cv2.FONT_HERSHEY_COMPLEX,0.7,(255,0,0),2)    
    fps = cv2.getTickFrequency()/(cv2.getTickCount()-timer)

    cv2.putText(img,str(int(fps)),(75,50),cv2.FONT_HERSHEY_COMPLEX,0.7,(255,0,0),2)
    cv2.imshow('Tracking',img)

    if cv2.waitKey(1) & 0xff==ord('q'):
        break