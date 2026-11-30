#!/bin/sh
# Assembles ../../cradle-to-grave.html from the parts in this folder.
cd "$(dirname "$0")"
{ cat head.html about.html; echo '<div id="fail">This ride needs WebGL 2, which this browser or device has not made available.</div>';
  echo '<script src="https://cdn.jsdelivr.net/npm/three@0.158.0/build/three.min.js"></script>';
  echo '<script>'; cat model.js; echo '</script>';
  echo '<script>'; echo '(function(){'; cat prelude.js core.js world.js stations.js audio.js app.js; echo '})();'; echo '</script>'; echo '</body>'; echo '</html>'; } > ../../cradle-to-grave.html
wc -c ../../cradle-to-grave.html
