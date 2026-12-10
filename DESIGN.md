# London 2300: design brief

A first-person video of someone walking through the City of London on a summer morning in 2300, rendered in
Blender. It should read as real footage someone filmed, not as a render or a sci-fi concept piece. This file is
the "what"; how it's built is up to the implementer.

## The bar

It must be indistinguishable from real footage: someone who knows what head-cam video looks like should not be able
to tell it was rendered, even watching closely. That means hunting down every giveaway, not just the big ones:
people, trees, materials, edges, glass, light, clutter, motion and the camera itself.

At the same time it must feel like 2300: a city that has changed as much in the next 300 years as it did in the last
300 (from Wren's steeples, horses and sailing ships to glass towers, the Tube and the internet). The test for each
idea is "would a thoughtful futurist find this plausible?", not "is this cautious?". What it must avoid is the
cheap version of sci-fi: neon, chrome, holograms for their own sake, everything glowing, or technology that ignores
physics, economics or people.

## Where we walk

Start at Bank junction, on the pavement in front of the Bank of England's south front (Threadneedle Street side),
looking at its windowless Soane curtain wall. The real geography should be right, so build the street layout from
real footprints (OpenStreetMap is fine) and model the landmarks in detail:

- **Bank of England:** Soane's single-storey, windowless curtain wall with Corinthian columns, the Tivoli corner at
  Princes Street/Lothbury, and Baker's taller 1920s-30s block rising behind it.
- **Royal Exchange:** to the east, across Threadneedle Street. A Corinthian portico (eight columns) with a sculpted
  pediment and the inscription "THE EARTH IS THE LORD'S AND THE FULLNESS THEREOF". In front of it are the Wellington
  equestrian statue and the war memorial.
- **Mansion House:** on the south side, a Palladian portico with six columns on a high podium of steps.
- **No 1 Poultry:** the striped pink and yellow postmodern corner between Poultry and Queen Victoria Street. It is
  listed, so it survives, with 300 years of weathering.
- Bank station entrances: stairwells at the corners, still in use.

The route is three continuous clips joined by jump cuts, as if the wearer stopped and restarted recording: (A) take
in the Bank of England, turn and look across the junction (Royal Exchange, Mansion House, the towers to the east),
then cross west into Poultry; (B) walk down Cheapside past St Mary-le-Bow's Wren steeple on the left; (C) enter St
Paul's Churchyard and end looking up at the dome. Every clip should start and end on a good shot.

Walking speed is about 1.3-1.4 m/s, with natural pauses to look at things.

## What the City is like in 2300

The reasoning matters as much as the look, so here it is in full. Stay consistent with it when filling in detail.

**The shape of the city: a preserved heritage core inside a vertical city.** London has protected St Paul's views
since 1938, and its heritage protections have only grown, so the core around Bank, Cheapside and St Paul's is kept as
a low historic precinct, the way old centres such as Venice's or Kyoto's are kept today. Everywhere outside the
protected view corridors, the city has gone up enormously. Structural materials of 2300 (carbon composites,
engineered timber hybrids, self-healing concretes, robotic assembly) make towers of 600 m to 1.5 km routine; the
first 1 km tower is already being built in the 2020s. So the defining image of this walk is the contrast: weathered
Portland stone and 18th-century streets at eye level, and beyond and above them, a mountain range of supertall towers
filling the sky to the east and north, and closing many of the street vistas. The towers stand well back from the
precinct (beyond Bishopsgate and Liverpool Street, roughly 300 m to 1.5 km away) and are spaced 150-300 m apart, as
wind, daylight and evacuation demand, in ranks that fade into the sky: a mountain range, not a bundle. Distance and
haze are also what sell their scale. It should take the breath away when the camera looks up, but it stays
architecture: calm, enormous, well made.

**The towers are a different kind of building.** Not glass boxes: tapering tripod or buttressed forms (bases of
70-120 m narrowing to slender spires) with an exposed structural megaframe of members several metres thick, deep sky gardens and whole forests planted at height, vast openings that let wind through, PV skins that
read as dark, faintly iridescent tiling, adaptive shading that shifts across the facades, and occasional wind
turbines in the voids. They are linked by sky bridges and elevated parks at several levels (around 150-400 m), so the
city is three-dimensional: there is a second "ground" up there. Haze and scale should make the farthest ones fade
into the sky.

**The air is in use.** Quiet electric air taxis and cargo drones fly in organised corridors high above the streets,
along the line of the old roads and the river, and dock at ports on the towers. From the street they are small moving
shapes and lights catching the sun at 400-800 m, with a faint hum, never swooping low over the heritage core. Small drones are
also visible tending the tower gardens.

**Robots are ordinary.** General-purpose robots have been part of daily life for generations, the way cars were for
the 20th century, so nobody looks at them. Several kinds share the street with people:
- humanoid service robots: slim, about human height, padded shells under knitted or woven fabric covers in muted
  colours, simple light-strip faces, worn and washed, in the liveries of whoever owns them (a cafe's, the City's).
  Every one is doing a job: carrying a crate into a cafe, sweeping, watering, serving a table, walking beside an
  elderly person. They never stand idle in the street, and nothing about them is menacing or chrome;
- heritage conservation robots working on the heritage itself (the Royal Exchange pediment, St Paul's drum):
  compact machines on cable tethers from the cornice, cleaning and repairing carvings behind a light protective mesh,
  with a small ground work zone and a stack of crisp new Portland blocks, because preserving the old core is a
  permanent job;
- quadruped porters with fabric-skirted legs carrying strapped crates beside their owners. Most freight moves
  underground and comes up through flush building-side lifts, so surface delivery bots are few;
- a few people using powered exoskeleton assists for walking or carrying.
Roughly one robot to every five to ten people.

**The streets belong to people.** There are no private vehicles, so there are no kerbs, carriageways or anti-ram
bollards: the surface is level, wall-to-wall shared stone (pale granite setts and big worn slabs) with a granite-lined
drainage rill. Besides walkers there are cyclists and small autonomous passenger pods moving at walking pace on lanes
marked only by an inlaid strip: low, open or glazed, with facing seats, a soft bumper skirt and no windscreen or
bonnet, because they never go faster than a walk. Street furniture is of its time: long carved stone benches, slim
waste-inlet columns feeding a pneumatic network instead of bins, stone drinking fountains with bronze spouts, and
light from canopy masts and arcades rather than lamps on wires.

**The City is lived in.** The financial district has long since dissolved into an automated economy, so the core is
residential, civic, cultural and visited. Ground floors hold repair and remake workshops, tea rooms, a public cool
refuge or bathhouse, clinics, grocers selling vertical-farm produce, and the Bank of England as a museum. Upper floors
have window boxes, people on balconies and drying laundry. Newer infill is 6-8 storeys: pale stone or rammed-earth
bases with deep shaded arcades, engineered-timber upper floors, deep loggias, external timber or ceramic shutters
(mostly closed on the sunny side), and roof pergolas with vines.

**The climate is hotter.** London in 2300 is plausibly 3-4C warmer than pre-industrial, with summers like southern
France's today. The City has adapted with far more trees (centuries-old London planes, plus holm oak, stone pine,
olive and cork oak), tensioned shade canopies high across the narrower streets, pale high-albedo paving, misting and
water. Lawns are dry, summer-gold meadow, thyme or gravel planting rather than green turf, and people cluster in the
shade. The Walbrook, the buried Roman-era river under Bank, is open again as a stone channel near Mansion House, with
steps where people sit. Swifts wheel round the steeples and the dome, parakeets chatter in the planes, and pigeons sit
on the cornices.
Bank sits on a hill about 12-15 m up, so the higher sea is out of sight.

**Heritage survives, cared for.** The Bank of England (probably a public building or museum now), the Royal Exchange,
Mansion House, No 1 Poultry, St Mary-le-Bow and St Paul's all stand, 300 years more weathered: rain-streaked and
sooty Portland stone (black crusts in sheltered recesses, bright rain-washed faces, streaks below every projection),
newer replacement stones and repairs in slightly different stone, worn step hollows, bronze run-off on plinths,
lichen. One or two weathered Victorian and Edwardian buildings survive among the newer infill.

**Information lives on surfaces and in eyewear.** Most information is personal (eyewear, implants), so there are
almost no billboards. What exists in public is subtle: names carved, inlaid in brass or painted on shopfronts,
wayfinding lines glowing faintly in the paving at junctions and station entrances, programmable glass that shows
slow, low-contrast content, small status lights on robots and pods. No floating holograms.

**People are of their time.** A busy summer morning: people walking, sitting and talking, dressed for heat in loose, layered,
draped garments of pale linen and technical weaves (longer lengths, wraps, cropped wide trousers, UV hoods and neck
capes; no jeans or logo T-shirts), many wide-brimmed hats and parasols, slim wraparound eyewear on most adults, and a
few visible exoskeleton assists. Diverse in every way: families, the elderly, people working.

**The day:** a June morning around 10-11 am, warm, with a hazy sun and a bright sky with some cloud. The air has a
little aerial haze, so distant things wash out, which also gives the towers their scale.

## The camera

This is footage from a head-mounted camera (smart glasses or a chest/head cam), recorded at about eye height
(1.65 m) while walking, at 30 fps. It's what makes or breaks the "real footage" feel, so:

- Step-driven motion: vertical bob of a few centimetres at the step frequency (around 1.8-2 steps a second),
  lateral sway at half that frequency, and a little roll and pitch coupled to them. It shouldn't be sinusoidal and
  perfect: vary it step by step, with heel-strike jolts.
- The head moves independently of the path: glances at landmarks with realistic easing and slight overshoot,
  looking up at tall things, and small idle drift. The bob settles during pauses.
- Light electronic stabilisation, so motion is damped but not removed.
- A wide lens (roughly 24 mm full-frame equivalent), a little barrel distortion and vignetting, slight chromatic
  aberration at the edges, motion blur from a 180-degree shutter, deep focus.
- Imperfect exposure: auto-exposure that lags slightly when the view moves between shade and bright sky, mild
  highlight clipping in the sky, sensor noise and grain, and mild compression softness.

## Deliverables

Three clips (about 81 s in total) joined into one video, 1920x1080 at 30 fps as H.264 mp4, plus a small 720p copy for
phones, and later a soundtrack (footsteps, the city, the air traffic). Work is judged on local stills and low-res
previews; full-quality frames are rendered on a rented GPU once the look is settled.
