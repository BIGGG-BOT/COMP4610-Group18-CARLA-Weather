"""Detector-only pedestrian lateral-motion anticipation; no actor/mask inputs.

Keep vehicle footprint control unchanged. Fit robust lateral motion from a
short visual track before a late pedestrian reaches the old centre corridor.
"""
import math
from statistics import median


class PedestrianMotion:
    def __init__(self):
        self.tracks={};self.next_id=0

    def update(self,detections,now,ego_speed_m_s):
        self.tracks={k:v for k,v in self.tracks.items() if now-v['last']<=.25}
        available=set(self.tracks);risks=[]
        for d in sorted(detections,key=lambda x:x['confidence'],reverse=True):
            if d['class_name']!='pedestrian':continue
            x1,y1,x2,y2=d['box'];cx=(x1+x2)/2;cy=(y1+y2)/2
            options=[(math.hypot(cx-self.tracks[k]['center'][0],cy-self.tracks[k]['center'][1]),k) for k in available]
            distance,key=min(options,default=(float('inf'),None))
            if distance>max(45,(x2-x1)):
                key=self.next_id;self.next_id+=1
                self.tracks[key]={'samples':[]}
            else:available.remove(key)
            track=self.tracks[key];track.update(last=now,center=(cx,cy))
            samples=[s for s in track['samples'] if now-s[0]<=.8]
            samples.append((now,d['estimated_lateral_m'],cx,d['estimated_distance_m'],ego_speed_m_s));track['samples']=samples
            d['visual_track_id']=key;d['estimated_lateral_velocity_m_s']=None;d['motion_hazard']=False
            if len(samples)<6 or now-samples[0][0]<.45:continue
            # Compensate image bearing motion caused by ego translation. Using
            # raw box-height lateral differences confuses scale jitter with walking.
            slopes=[((a[3]+b[3])/2)*(b[2]-a[2])/(400*(b[0]-a[0]))
                    -((a[2]+b[2])/2-400)*(a[4]+b[4])/800
                    for i,a in enumerate(samples) for b in samples[i+1:] if b[0]-a[0]>=.25]
            if not slopes:continue
            velocity=median(slopes);lat=d['estimated_lateral_m']
            d['estimated_lateral_velocity_m_s']=velocity
            inward=velocity*(1 if lat>=0 else -1)<-.35
            consistent=sum(v*lat<0 for v in slopes)/len(slopes)>=.65
            future=lat+velocity*2.
            # Entering the original pedestrian corridor within two seconds.
            enters=(abs(future)<1.9 or lat*future<0)
            if inward and consistent and abs(velocity)<=3.5 and abs(lat)<4 and enters and y2>225 and d['estimated_distance_m']<20:
                d['motion_hazard']=True;risks.append(d)
        return bool(risks),risks
