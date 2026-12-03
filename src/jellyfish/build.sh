#!/bin/sh
# Assembles ../../jellyfish.html from the parts in this folder.
cd "$(dirname "$0")"
APP=${1:-app.js}
{ cat head.html; [ -f about.html ] && cat about.html; echo '<script src="https://cdn.jsdelivr.net/npm/three@0.158.0/build/three.min.js"></script>'; echo '<script>'; cat model.js shaders.js gfx.js "$APP"; echo '</script>'; echo '</body>'; echo '</html>'; } > ../../jellyfish.html
wc -c ../../jellyfish.html
