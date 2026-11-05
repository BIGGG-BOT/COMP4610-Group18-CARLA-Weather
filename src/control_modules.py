"""Explicit perception -> geometry -> hazard -> command interfaces.
Only boxes and ego speed enter ordinary control; no actor truth is consumed.
"""
import math
FOCAL=400.;WIDTH=800;HEIGHT=450

def estimate(detections):
    for d in detections:
        if d['class_name'] not in ('vehicle','pedestrian'):continue
        x1,y1,x2,y2=d['box'];height=1.7 if d['class_name']=='pedestrian' else 1.5
        z=height*FOCAL/max(y2-y1,1)
        d['estimated_distance_m']=z
        d['estimated_lateral_m']=((x1+x2)/2-WIDTH/2)*z/FOCAL
        d['estimated_half_width_m']=(x2-x1)*z/(2*FOCAL)
    return detections

def hazards(detections,policy='reference'):
    result=[]
    for d in detections:
        if d['class_name'] not in ('vehicle','pedestrian'):continue
        z=d['estimated_distance_m'];lat=d['estimated_lateral_m'];y2=d['box'][3]
        if policy=='footprint' and d['class_name']=='vehicle':
            intersects=abs(lat)-d['estimated_half_width_m']<1.15
        else:intersects=abs(lat)<1.9
        if y2>HEIGHT/2 and z<20 and intersects:result.append(d)
    return bool(result),result

def sweep_overlap(ax,ay,bx,by,vx,vy,half_x,half_y,horizon=2.):
    """Evaluation-only constant-velocity overlap of route-aligned footprints."""
    enter,leave=0.,horizon
    for delta,velocity,extent in [(bx-ax,vx,half_x),(by-ay,vy,half_y)]:
        if abs(velocity)<1e-8:
            if abs(delta)>extent:return False
        else:
            t1=(-extent-delta)/velocity;t2=(extent-delta)/velocity
            enter=max(enter,min(t1,t2));leave=min(leave,max(t1,t2))
    return enter<=leave and leave>=0
