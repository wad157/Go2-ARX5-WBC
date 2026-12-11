"""Render a replay from measured simulator states."""

import subprocess

import mujoco
from PIL import Image, ImageDraw, ImageFont


def export_video(scene):
    if not scene.history:
        return
    width, height = 792, 540
    scene.model.vis.global_.offwidth = width
    scene.model.vis.global_.offheight = height
    for i in range(scene.model.ngeom):
        name = scene.model.geom(i).name
        if name.startswith('robot/link6_collision_') and name.endswith(('_2', '_3')):
            scene.model.geom_rgba[i] = [.95, .59, .16, 1.]
        elif name.startswith('robot/'):
            scene.model.geom_rgba[i] = [.65, .72, .79, 1.]
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.62, 0, .40]
    camera.distance, camera.azimuth, camera.elevation = 1.9, 136, -23
    movie = scene.output / 'ground_pick.mp4'
    encoder = subprocess.Popen(
        ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pixel_format', 'rgb24',
         '-video_size', f'{width}x{height}', '-framerate', '15', '-i', '-', '-an', '-threads', '2',
         '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p',
         '-movflags', '+faststart', str(movie)], stdin=subprocess.PIPE,
    )
    font = ImageFont.truetype('DejaVuSans.ttf', 18)
    data = mujoco.MjData(scene.model)
    try:
        with mujoco.Renderer(scene.model, width=width, height=height) as renderer:
            for qpos, phase, clearance in scene.history:
                data.qpos[:] = qpos
                mujoco.mj_forward(scene.model, data)
                renderer.update_scene(data, camera)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                frame = Image.fromarray(renderer.render().copy())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, width, 42), fill='#122131')
                draw.text((14, 8), f'{phase.upper()}    |    Object clearance {max(0., clearance) * 100:.1f} cm',
                          font=font, fill='white')
                encoder.stdin.write(frame.tobytes())
            frame.save(scene.output / 'final_frame.png')
    finally:
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError('ffmpeg failed to encode the replay.')
