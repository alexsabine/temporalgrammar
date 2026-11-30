'use strict';
const TEST = window.__TEST || null;
const canvas = document.getElementById('stage');
if (!window.THREE || !canvas.getContext('webgl2')) { document.getElementById('fail').style.display = 'grid'; return; }
const $ = id => document.getElementById(id), lerp = RIDE.lerp, PI = Math.PI, TAU = Math.PI * 2, ST = RIDE.ST, NST = RIDE.NST;
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x000000);
const camera = new THREE.PerspectiveCamera(62, 16 / 9, .12, 1700); let ASPECT = 16 / 9;
const TR = RIDE.buildTrack();
