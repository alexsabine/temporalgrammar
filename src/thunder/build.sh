#!/bin/sh
# Assembles ../../thunder.html from the parts in this folder.
cd "$(dirname "$0")"
{ cat head.html about.html; echo '<script id="thunder-model">'; cat model.js; echo '</script>'; echo '<script>'; cat app.js; echo '</script>'; echo '</body>'; echo '</html>'; } > ../../thunder.html
wc -c ../../thunder.html
