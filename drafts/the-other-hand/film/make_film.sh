#!/bin/sh
# Makes the-other-hand.mp4 from the workshop page and the narrated soundtrack.
# The page is served on this machine only while it is filmed. Filming is slow without a graphics card: about a second a frame.
cd "$(dirname "$0")"; W=../workshop; N=$(python3 -c "import json,math;print(math.ceil(json.load(open('../timing.json'))['total']*24))")
(cd $W && python3 -m http.server 8791 --bind 127.0.0.1 >/dev/null 2>&1 & echo $! > /tmp/other-hand-server.pid); sleep 1
node capture.js 0 $((N-1)) "${FRAMES:-frames}"; kill "$(cat /tmp/other-hand-server.pid)"
T=$(python3 -c "import json;print(json.load(open('../timing.json'))['total'])")
# the watermark ball sits bottom right, and the film carries its title, artist and copyright, as the other films do
ffmpeg -v error -y -framerate 24 -i "${FRAMES:-frames}/%05d.jpg" -i ../../../museum/img/ball.png -i ../the-other-hand-narrated.mp3 \
  -filter_complex "[1:v]scale=40:40:flags=lanczos[b];[0:v][b]overlay=1224:666,fade=in:st=0:d=1.5:color=0x0c1a16,fade=out:st=$(python3 -c "print($T-1.7)"):d=1.6:color=0x0c1a16,format=yuv420p[v]" \
  -map "[v]" -map 2:a -af "afade=out:st=$(python3 -c "print($T-2.2)"):d=2.1" -c:v libx264 -crf 23 -preset slow -profile:v high -level 3.1 -c:a aac -b:a 160k -ar 48000 -movflags +faststart -t "$T" \
  -metadata title="The Other Hand" -metadata artist="Alexander Sabine" -metadata comment="albionrose.ai / temporalgrammar.ai / honami.co.uk" -metadata copyright="Copyright 2026 Alexander Sabine. All rights reserved." ../../../museum/films/the-other-hand.mp4
ls -la ../../../museum/films/the-other-hand.mp4
