// Shared home model: components, hidden service routes, flow rules and fault walkthroughs.
// Photo coordinates are pixels in the original 1500 x 2000 photos. Model coordinates are metres.

export const SYSTEMS = {
  power:    { name: 'Shower circuit',   color: '#ffab1f', body: '#d9dcdf' },
  lighting: { name: 'Lighting circuit', color: '#ffe873', body: '#d9dcdf' },
  cold:     { name: 'Cold water',       color: '#4db8ff', body: '#c98d5e' },
  hot:      { name: 'Hot water',        color: '#ff6f5c', body: '#c98d5e' },
  waste:    { name: 'Waste and soil',   color: '#b9a2ff', body: '#e4e4dc' },
};

export const CONFIDENCE = {
  seen:     'Seen in photo',
  inferred: 'Inferred route',
  survey:   'Needs a survey',
};

// Landing photo: plates lean slightly with perspective, so "vertical" follows this line.
const L = (y, dx = 0) => [836 - 0.02 * y + dx, y];
// Bathroom photo: a point on the face of the tiled boxing. x in pixels, v = 0 at the shelf, 1 at the floor.
const top = x => 705 + (x - 905) * 0.345;
const bot = x => 1270 + (x - 905) * 1.226;
export const F = (x, v) => [x, top(x) + v * (bot(x) - top(x))];

export const COMPONENTS = [
  { id: 'iso', name: 'Shower isolator', sys: 'power', conf: 'seen',
    spec: '45 A double-pole switch with neon',
    what: 'Cuts both live and neutral to one high-load appliance. Outside a bathroom, that is almost always an electric shower.',
    fails: 'Neon off with the switch on means no supply is reaching it. A warm, buzzing or discoloured plate means stop using it.',
    at: { landing: [828, 384], model: [1.45, 1.58, 3.47] } },
  { id: 'sw2', name: 'Light switch, 2-gang', sys: 'lighting', conf: 'seen',
    spec: '6 A circuit, 1.5 mm² cable',
    what: 'Two switches on one plate. One works the bathroom light. The other is probably the landing light.',
    fails: 'One gang dead usually means a lamp or the switch itself. Both dead points back to the circuit breaker.',
    at: { landing: [815, 1000], model: [1.45, 1.2, 3.47] } },
  { id: 'swlow', name: 'Low single switch', sys: 'lighting', conf: 'survey',
    spec: 'Purpose not confirmed',
    what: 'Sits about 650 mm off the floor. Most likely a fan isolator, or the feed to a towel rail or mirror. One visit with a tester settles it.',
    fails: 'If the fan is dead and the light works, check this switch has not been knocked off.',
    at: { landing: [798, 1905], model: [1.45, 0.65, 3.47] } },
  { id: 'chase', name: 'Cables in this wall', sys: 'power', conf: 'inferred',
    spec: 'Vertical safe zone above each plate',
    what: 'Cables are normally run straight up or down from a switch. Treat the strip above and below these three plates as live.',
    fails: 'Never drill or fix into this strip. A picture hook here is the classic way to trip a whole circuit.',
    at: { landing: [1000, 640], model: [1.45, 2.25, 3.36] } },
  { id: 'fan', name: 'Extractor fan', sys: 'lighting', conf: 'seen',
    spec: 'Ceiling fan, ducted through the loft or wall',
    what: 'Clears steam. Usually fed from the lighting circuit and runs on a timer after the light goes off.',
    fails: 'Noisy or weak fans are usually dust in the grille or a failed motor. Mould on the ceiling follows quickly.',
    at: { landing: [145, 38], model: [0.55, 2.56, 0.9] } },
  { id: 'cu', name: 'Consumer unit', sys: 'power', conf: 'survey',
    spec: 'Location to confirm',
    what: 'The fuse board. Every circuit here starts at a labelled breaker. Shown on the landing only as a placeholder.',
    fails: 'A tripped breaker sits in the middle or down position. If it trips again straight after a reset, leave it off.',
    at: { model: [2.24, 1.72, 3.9] } },
  { id: 'shower', name: 'Electric shower', sys: 'power', conf: 'inferred',
    spec: '8.5 to 10.5 kW, 10 mm² cable, 30 mA RCD',
    what: 'Not in either photo. Assumed over the bath because of the isolator outside and the glass screen.',
    fails: 'No power light, lukewarm water or a tripping RCD are the three usual complaints.',
    at: { model: [0.09, 1.5, 1.05] } },
  { id: 'lamp', name: 'Ceiling light', sys: 'lighting', conf: 'seen',
    spec: 'Glass pendant',
    what: 'Fed from the lighting circuit through the 2-gang switch on the landing.',
    fails: 'Try a new lamp first. Flicker that follows the switch is a loose connection.',
    at: { bathroom: [1462, 70], model: [1.15, 2.2, 1.7] } },
  { id: 'cistern', name: 'Concealed cistern', sys: 'cold', conf: 'inferred',
    spec: 'About 6 litres, inside the tiled boxing',
    what: 'A back-to-wall pan has no visible tank, so the cistern sits in the boxing behind it. It holds a fill valve and a flush valve.',
    fails: 'Constant trickle into the pan is a worn flush valve seal. Hissing that never stops is the fill valve.',
    at: { bathroom: F(1005, 0.26), model: [2.19, 0.66, 0.45] } },
  { id: 'wc', name: 'WC pan', sys: 'waste', conf: 'seen',
    spec: 'Back-to-wall, floor fixed',
    what: 'The pan connects straight back into the boxing. Flush water arrives at the top rear and waste leaves low at the back.',
    fails: 'Water on the floor at the back of the pan points to the pan connector inside the boxing.',
    at: { bathroom: [790, 1165], model: [1.72, 0.44, 0.45] } },
  { id: 'soil', name: 'Soil pipe', sys: 'waste', conf: 'inferred',
    spec: '110 mm, drops to the outside stack',
    what: 'Carries everything from the pan, and the basin waste joins it. Shown dropping at the window corner. The exact exit needs confirming.',
    fails: 'Gurgling in the basin when the toilet flushes means a partial blockage or poor venting.',
    at: { bathroom: F(925, 0.9), model: [2.19, 0.2, 0.14] } },
  { id: 'isovalve', name: 'Isolating valve', sys: 'cold', conf: 'inferred',
    spec: '15 mm quarter-turn, screwdriver slot',
    what: 'Shuts off water to the cistern alone. Slot in line with the pipe is open. Across the pipe is closed.',
    fails: 'This is the first thing to turn when the toilet will not stop filling.',
    at: { bathroom: F(1110, 0.74), model: [2.19, 0.32, 0.78] } },
  { id: 'panel', name: 'Access panel', sys: 'waste', conf: 'seen',
    spec: 'Tiled hatch with chrome trim',
    what: 'The only way into the boxing without breaking tiles. The basin trap and valves should be behind it.',
    fails: 'Any trade working on the basin or cistern starts here. Keep it clear.',
    at: { bathroom: [1292, 1432], model: [2.06, 0.3, 1.5] } },
  { id: 'trap', name: 'Basin trap', sys: 'waste', conf: 'inferred', labelRight: true,
    spec: '32 mm bottle trap',
    what: 'A water seal that stops drain smells. It is also where hair and soap collect.',
    fails: 'Slow draining is nearly always here. It unscrews by hand with a bowl underneath.',
    at: { bathroom: F(1237, 0.47), model: [2.19, 0.55, 1.5] } },
  { id: 'basin', name: 'Wall-hung basin', sys: 'cold', conf: 'seen',
    spec: 'Hot and cold feeds, 32 mm waste',
    what: 'Hung off the boxing. Its feeds and waste go straight back into the cavity.',
    fails: 'Dripping under the basin is usually a flexible tap connector. These are cheap and quick to replace.',
    at: { bathroom: [1310, 985], model: [1.86, 0.92, 1.5] } },
  { id: 'feeds', name: 'Hot and cold feeds', sys: 'hot', conf: 'inferred',
    spec: '15 mm copper, low in the boxing',
    what: 'Assumed to run along the bottom of the boxing from the landing end. Hot is drawn above cold.',
    fails: 'A damp patch on the ceiling below, along this line, is a joint weeping.',
    at: { bathroom: F(1425, 0.9), model: [2.19, 0.12, 2.1] } },
  { id: 'stopcock', name: 'Main stopcock', sys: 'cold', conf: 'survey',
    spec: 'Location to confirm',
    what: 'Shuts off all cold water to the house. Usually under the kitchen sink. Everyone in the home should know where it is.',
    fails: 'In any leak you cannot isolate locally, this is the first move.',
    at: { model: [2.19, 0.02, 4.25] } },
  { id: 'bath', name: 'Bath', sys: 'waste', conf: 'seen',
    spec: '40 mm waste under the bath',
    what: 'Glimpsed through the doorway. Its waste and overflow run under the floor to the soil pipe.',
    fails: 'A stain on the ceiling below that grows after baths is the waste or overflow seal.',
    at: { landing: [228, 990], model: [0.36, 0.6, 1.9] } },
];

// Hidden routes. w is the drawn width in photo pixels; r the tube radius in metres.
export const PATHS = [
  // Landing wall
  { id: 'shSupply', sys: 'power', scene: 'landing', w: 26, pts: [L(0, -15), L(352, -15)] },
  { id: 'shLoad',   sys: 'power', scene: 'landing', w: 26, pts: [L(352, 15), L(0, 15)] },
  { id: 'ltDrop',   sys: 'lighting', scene: 'landing', w: 14, pts: [L(0, -112), L(985, -112), [790, 1000]] },
  { id: 'fanDrop',  sys: 'lighting', scene: 'landing', w: 14, pts: [L(0, 112), L(1890, 112), [822, 1905]] },
  // Bathroom boxing
  { id: 'coldMain',    sys: 'cold', scene: 'bathroom', w: 12, pts: [F(1500, 0.935), F(1290, 0.935), F(1110, 0.935)] },
  { id: 'coldCistern', sys: 'cold', scene: 'bathroom', w: 12, pts: [F(1110, 0.935), F(1110, 0.3), F(1085, 0.3)] },
  { id: 'coldBasin',   sys: 'cold', scene: 'bathroom', w: 12, pts: [F(1290, 0.935), F(1290, 0.2)] },
  { id: 'hotBasin',    sys: 'hot',  scene: 'bathroom', w: 12, pts: [F(1500, 0.88), F(1335, 0.88), F(1335, 0.2)] },
  { id: 'wasteBasin',  sys: 'waste', scene: 'bathroom', w: 22,
    pts: [F(1262, 0.2), F(1262, 0.52), F(1228, 0.52), F(1228, 0.44), F(1185, 0.44), F(1185, 0.7), F(1040, 0.78), F(1005, 0.8)] },
  { id: 'flush', sys: 'waste', scene: 'bathroom', w: 30, pts: [F(1005, 0.5), F(1005, 0.61), [968, F(1005, 0.61)[1] + 6]] },
  { id: 'soil',  sys: 'waste', scene: 'bathroom', w: 56, pts: [[962, F(1005, 0.8)[1]], F(1005, 0.8), F(928, 0.8), F(928, 1.12)] },

  // 3D model
  { id: 'shSupply', sys: 'power', scene: 'model', r: 0.012,
    pts: [[2.24, 1.95, 3.9], [2.24, 2.68, 3.9], [2.24, 2.68, 3.36], [1.43, 2.68, 3.36], [1.43, 1.6, 3.36]] },
  { id: 'shLoad', sys: 'power', scene: 'model', r: 0.012,
    pts: [[1.47, 1.6, 3.36], [1.47, 2.72, 3.36], [1.47, 2.72, 1.05], [-0.03, 2.72, 1.05], [-0.03, 1.55, 1.05]] },
  { id: 'ltFeed', sys: 'lighting', scene: 'model', r: 0.008,
    pts: [[2.2, 1.95, 3.9], [2.2, 2.64, 3.9], [2.2, 2.64, 3.36], [1.36, 2.64, 3.36]] },
  { id: 'ltDrop', sys: 'lighting', scene: 'model', r: 0.008, pts: [[1.36, 2.64, 3.36], [1.36, 1.2, 3.36]] },
  { id: 'ltLamp', sys: 'lighting', scene: 'model', r: 0.008, pts: [[1.36, 2.64, 3.36], [1.15, 2.64, 3.36], [1.15, 2.64, 1.7], [1.15, 2.3, 1.7]] },
  { id: 'fanDrop', sys: 'lighting', scene: 'model', r: 0.008, pts: [[1.15, 2.64, 3.36], [1.54, 2.64, 3.3], [1.54, 0.65, 3.36]] },
  { id: 'fanFeed', sys: 'lighting', scene: 'model', r: 0.008, pts: [[1.15, 2.64, 1.7], [0.55, 2.64, 1.7], [0.55, 2.64, 0.9]] },
  { id: 'coldMain', sys: 'cold', scene: 'model', r: 0.011,
    pts: [[2.19, -0.1, 4.4], [2.19, -0.1, 2.3], [2.19, 0.1, 2.3], [2.19, 0.1, 1.56], [2.19, 0.1, 0.78]] },
  { id: 'coldCistern', sys: 'cold', scene: 'model', r: 0.011, pts: [[2.19, 0.1, 0.78], [2.19, 0.62, 0.78], [2.19, 0.62, 0.68]] },
  { id: 'coldBasin', sys: 'cold', scene: 'model', r: 0.011, pts: [[2.19, 0.1, 1.56], [2.19, 0.78, 1.56], [2.0, 0.78, 1.56]] },
  { id: 'hotBasin', sys: 'hot', scene: 'model', r: 0.011,
    pts: [[2.25, -0.1, 4.4], [2.25, -0.1, 2.36], [2.25, 0.16, 2.36], [2.25, 0.16, 1.44], [2.25, 0.78, 1.44], [2.0, 0.78, 1.44]] },
  { id: 'coldBath', sys: 'cold', scene: 'model', r: 0.011,
    pts: [[2.19, -0.1, 2.75], [0.3, -0.1, 2.75], [0.3, -0.1, 2.4], [0.3, 0.5, 2.4]] },
  { id: 'hotBath', sys: 'hot', scene: 'model', r: 0.011,
    pts: [[2.25, -0.1, 2.82], [0.42, -0.1, 2.82], [0.42, -0.1, 2.4], [0.42, 0.5, 2.4]] },
  { id: 'coldShower', sys: 'cold', scene: 'model', r: 0.011,
    pts: [[0.3, -0.1, 2.4], [-0.03, -0.1, 2.4], [-0.03, -0.1, 1.12], [-0.03, 1.4, 1.12]] },
  { id: 'wasteBasin', sys: 'waste', scene: 'model', r: 0.02,
    pts: [[1.95, 0.74, 1.5], [2.19, 0.74, 1.5], [2.19, 0.5, 1.5], [2.19, 0.3, 1.4], [2.19, 0.24, 0.5]] },
  { id: 'flush', sys: 'waste', scene: 'model', r: 0.024, pts: [[2.19, 0.46, 0.45], [2.19, 0.38, 0.45], [2.05, 0.38, 0.45]] },
  { id: 'soil', sys: 'waste', scene: 'model', r: 0.055,
    pts: [[2.02, 0.2, 0.45], [2.19, 0.2, 0.45], [2.19, 0.2, 0.14], [2.19, -0.5, 0.14]] },
  { id: 'wasteBath', sys: 'waste', scene: 'model', r: 0.022,
    pts: [[0.36, 0.08, 1.0], [0.36, -0.12, 1.0], [0.36, -0.14, 0.14], [2.19, -0.18, 0.14]] },
];

export const SCENARIOS = [
  { id: 'shower-dead', title: 'Shower has no power', sys: 'power', level: 'check',
    scene: 'landing', suspects: ['iso', 'cu', 'shower'],
    steps: [
      'Look at the red neon on the isolator. Lit means power is reaching the wall.',
      'Neon off: find the breaker marked Shower at the consumer unit and reset it once.',
      'Neon on but the shower is dead: the fault is in the shower unit, not the house wiring.',
      'If the breaker trips again, leave it off.',
    ],
    call: 'Electrician registered with NICEIC or NAPIT. Bathroom electrical work is notifiable under Part P.',
    urgency: 'Book within a few days. Leave the isolator off until then.' },
  { id: 'rcd-trip', title: 'Power trips when the shower runs', sys: 'power', level: 'urgent',
    scene: 'landing', suspects: ['shower', 'iso'],
    steps: [
      'Turn the isolator off and leave it off.',
      'Reset the RCD. If everything else now stays on, the shower circuit is the cause.',
      'Do not use the shower again. An RCD trip under load usually means water has reached a live part.',
    ],
    call: 'Electrician, same or next day.',
    urgency: 'Do not use the shower.' },
  { id: 'lights-out', title: 'Bathroom light and fan both dead', sys: 'lighting', level: 'diy',
    scene: 'landing', suspects: ['sw2', 'swlow', 'lamp', 'cu'],
    steps: [
      'Check other upstairs lights. If they are all out, the lighting breaker has tripped. A blown lamp often does this.',
      'Reset the breaker, then replace the lamp.',
      'If only the fan is dead, check the low switch on the landing has not been turned off.',
      'A trip that returns with a new lamp fitted needs an electrician.',
    ],
    call: 'Electrician, if a reset and a new lamp do not fix it.',
    urgency: 'Not urgent unless there is a burning smell.' },
  { id: 'wc-running', title: 'Toilet keeps running', sys: 'cold', level: 'check',
    scene: 'bathroom', suspects: ['cistern', 'isovalve', 'panel'],
    steps: [
      'Open the access panel and turn the isolating valve a quarter turn so the slot sits across the pipe. This stops the waste of water.',
      'A steady trickle into the pan means the flush valve seal is worn.',
      'A hiss that never stops means the fill valve is not shutting off.',
      'Both parts are inside the concealed cistern and are replaced through the boxing.',
    ],
    call: 'Plumber. Tell them it is a concealed cistern behind tiled boxing with one access panel.',
    urgency: 'Within a week. A running cistern can waste 200 litres or more a day.' },
  { id: 'basin-slow', title: 'Basin drains slowly', sys: 'waste', level: 'diy',
    scene: 'bathroom', suspects: ['trap', 'panel'],
    steps: [
      'Run the tap here to see the water back up at the trap.',
      'Open the access panel and put a bowl under the trap.',
      'Unscrew the trap by hand, clear the hair and soap, and refit it hand tight.',
      'If the toilet gurgles when the basin empties, the blockage is further on in the soil pipe.',
    ],
    call: 'Plumber or drainage firm, only if clearing the trap does not help.',
    urgency: 'Low.' },
  { id: 'leak-below', title: 'Water coming through the ceiling below', sys: 'cold', level: 'urgent',
    scene: 'bathroom', suspects: ['stopcock', 'isovalve', 'feeds', 'soil', 'bath'],
    steps: [
      'Turn off the main stopcock.',
      'Switch off the lighting circuit for the floor below if water is near a light fitting.',
      'Note when it happens. Constant means a feed pipe. Only after a flush or a bath means a waste.',
      'Open the access panel and look for water in the bottom of the boxing.',
    ],
    call: 'Emergency plumber. Give them the timing you noted. It tells them which pipe before they arrive.',
    urgency: 'Now.' },
];

// What is moving in each route right now. Returns { speed, dead } with speed 0 for no flow.
export function flowOf(id, sys, S) {
  const sc = S.scenario;
  const fl = S.now - S.flushAt;
  const flushing = fl >= 0 && fl < 3.5;
  const refill = fl >= 1.5 && fl < 11;
  if (sys === 'power') {
    if (sc === 'shower-dead' || sc === 'rcd-trip') return { speed: 0, dead: true };
    if (id === 'shSupply') return { speed: S.iso ? 1 : 0, dead: false };
    return { speed: S.iso ? 1 : 0, dead: !S.iso };
  }
  if (sys === 'lighting') {
    if (sc === 'lights-out') return { speed: 0, dead: true };
    return { speed: S.light ? 0.8 : 0, dead: false };
  }
  const running = sc === 'wc-running';
  switch (id) {
    case 'coldMain':    return { speed: S.tap || refill ? 1 : running ? 0.35 : 0 };
    case 'coldCistern': return { speed: refill ? 1 : running ? 0.35 : 0 };
    case 'coldBasin':
    case 'hotBasin':    return { speed: S.tap ? 1 : 0 };
    case 'wasteBasin':  return { speed: S.tap ? (sc === 'basin-slow' ? 0.18 : 0.9) : 0 };
    case 'flush':       return { speed: flushing ? 1.6 : running ? 0.25 : 0 };
    case 'soil':        return { speed: flushing ? 1.4 : S.tap || running ? 0.4 : 0 };
    default:            return { speed: 0 };
  }
}

// Cistern water level, 0 to 1.
export function cisternLevel(S) {
  const fl = S.now - S.flushAt;
  if (fl >= 0 && fl < 3.5) return 1 - 0.85 * (fl / 3.5);
  if (fl >= 3.5 && fl < 11) return 0.15 + 0.85 * ((fl - 3.5) / 7.5);
  if (S.scenario === 'wc-running') return 0.86 + 0.05 * Math.sin(S.now * 1.3);
  return 1;
}
