def iou(a,b):
    x,y,w,h=a
    X,Y,W,H=b
    inter=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return inter/(w*h+W*H-inter) if inter else 0.

def pair(gt,detections):
    result={}
    for box in sorted(detections,key=lambda x:-x["score"]):
        if box["score"]<.5: continue
        options=[(iou(a["bbox"],box["bbox"]),a["id"]) for a in gt if a["image_id"]==box["image_id"] and a["id"] not in result]
        if options and max(options)[0]>=.5:
            overlap,key=max(options); result[key]={"bbox":box["bbox"],"iou":overlap,"score":box["score"]}
    return result

