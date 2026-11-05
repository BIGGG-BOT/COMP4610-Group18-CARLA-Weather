"""Independent simulator-mask curriculum for side/near/truncated vehicles.
Town01 groups develop/train; Town03 is a withheld confirmation image set.
These are NEW development data, never retroactively added to old pilot tests.
"""
import argparse,json,random,queue,time,hashlib
from pathlib import Path
import carla,cv2,numpy as np
from collect_weather_training import labels_from_mask,read_frame

def save(p,x):p.write_text(json.dumps(x,indent=2),encoding='utf-8')
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);rng=random.Random(51105);records=[]
    client=carla.Client('127.0.0.1',2000);client.set_timeout(120)
    maps=client.get_available_maps()
    if not any(m.endswith('/Town03') for m in maps):raise RuntimeError('Town03 required for confirmation holdout')
    for town,n in [('Town01',70),('Town03',10)]:
        world=client.load_world(town);old=world.get_settings();settings=world.get_settings()
        settings.synchronous_mode=True;settings.fixed_delta_seconds=.05;world.apply_settings(settings)
        library=world.get_blueprint_library();cameras=[];queues=[];actors=[]
        try:
            for kind in ['sensor.camera.rgb','sensor.camera.instance_segmentation']:
                bp=library.find(kind)
                for key,v in [('image_size_x','800'),('image_size_y','450'),('fov','90'),('sensor_tick','0.0')]:bp.set_attribute(key,v)
                camera=world.spawn_actor(bp,carla.Transform(carla.Location(z=4)))
                q=queue.Queue();camera.listen(q.put);cameras.append(camera);queues.append(q)
            def tick(n=1):
                for _ in range(n):
                    frame=world.tick();images=[read_frame(q,frame) for q in queues]
                return images
            spawns=world.get_map().get_spawn_points()
            candidates=[s for s in spawns if not world.get_map().get_waypoint(s.location).is_junction]
            rng.shuffle(candidates)
            bps=[library.find(x) for x in ['vehicle.audi.a2','vehicle.tesla.model3','vehicle.nissan.patrol','vehicle.lincoln.mkz_2020']]
            for g in range(n):
                for actor in actors:actor.destroy()
                actors=[];origin=candidates[g%len(candidates)];f=origin.get_forward_vector();r=origin.get_right_vector()
                split='test' if town=='Town03' else ('val' if g%7==0 else 'train')
                base_dist=rng.choice([3.5,5,7,10,14,20,28]);lateral=rng.uniform(-3.8,3.8)
                bp=rng.choice(bps)
                if bp.has_attribute('color'):bp.set_attribute('color',rng.choice(bp.get_attribute('color').recommended_values))
                loc=origin.location+f*base_dist+r*lateral;loc.z+=.2
                yaw=origin.rotation.yaw+rng.choice([-105,-90,-70,-30,0,30,70,90,105,180])
                target=world.try_spawn_actor(bp,carla.Transform(loc,carla.Rotation(yaw=yaw)))
                if target:target.apply_control(carla.VehicleControl(brake=1));actors.append(target)
                walkloc=origin.location+f*rng.uniform(7,28)+r*rng.choice([-5,-3,3,5]);walkloc.z+=1
                walker=world.try_spawn_actor(library.find('walker.pedestrian.0001'),carla.Transform(walkloc))
                if walker:walker.apply_control(carla.WalkerControl(speed=0));actors.append(walker)
                tick(30)
                if target:target.set_simulate_physics(False)
                poses=[]
                for j in range(5):
                    loc=origin.location+f*(1.5+j*.25)+r*rng.uniform(-.25,.25);loc.z+=2.4
                    poses.append(carla.Transform(loc,carla.Rotation(pitch=rng.uniform(-3,2),yaw=origin.rotation.yaw+rng.uniform(-3,3))))
                for weather,preset in [('clear','ClearNoon'),('rain','HardRainNoon')]:
                    world.set_weather(getattr(carla.WeatherParameters,preset));tick(10)
                    for j,pose in enumerate(poses):
                        for cam in cameras:cam.set_transform(pose)
                        rgb,mask=tick(3);assert rgb.frame==mask.frame
                        bgr=np.frombuffer(rgb.raw_data,np.uint8).reshape(450,800,4)[:,:,:3].copy()
                        labels=labels_from_mask(np.frombuffer(mask.raw_data,np.uint8).reshape(450,800,4))
                        stem=f'{town}_g{g:03d}_{j}_{weather}'
                        for kind in ['images','labels']:(out/kind/split).mkdir(parents=True,exist_ok=True)
                        image=out/'images'/split/(stem+'.jpg');label=out/'labels'/split/(stem+'.txt')
                        cv2.imwrite(str(image),bgr,[cv2.IMWRITE_JPEG_QUALITY,95]);lines=[]
                        for obj in labels:
                            x1,y1,x2,y2=obj['box'];lines.append(f"{obj['class_id']} {(x1+x2)/1600:.8f} {(y1+y2)/900:.8f} {(x2-x1)/800:.8f} {(y2-y1)/450:.8f}")
                        label.write_text('\n'.join(lines),encoding='utf-8')
                        records.append({'stem':stem,'split':split,'map':town,'group':f'{town}_{g}', 'weather':weather,
                            'frame':rgb.frame,'image':str(image),'label':str(label),'labels':labels,
                            'image_sha256':hashlib.sha256(image.read_bytes()).hexdigest(),'label_sha256':hashlib.sha256(label.read_bytes()).hexdigest()})
                save(out/'manifest.json',records);save(out/'progress.json',{'map':town,'groups_done':g+1,'images':len(records)})
                print(town,g+1,len(records),flush=True)
        finally:
            for actor in cameras+actors:
                try:
                    if hasattr(actor,'stop'):actor.stop()
                    actor.destroy()
                except RuntimeError:pass
            world.apply_settings(old)
    save(out/'design.json',{'split':'Whole configuration groups; Town03 test withheld. Old 120 trials are development, not unseen validation.',
        'classes':{0:'vehicle',1:'pedestrian'},'seed':51105,'samples':len(records)})
if __name__=='__main__':main()
