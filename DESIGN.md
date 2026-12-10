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
filling the sky to the east and north, and closing many of the street vistas. It should take the breath away when the
camera looks up, but it stays architecture: calm, enormous, well made.

**The towers are a different kind of building.** Not glass boxes: slender, tapering forms with exposed structural
lattices, deep sky gardens and whole forests planted at height, vast openings that let wind through, PV skins that
read as dark, faintly iridescent tiling, adaptive shading that shifts across the facades, and occasional wind
turbines in the voids. They are linked by sky bridges and elevated parks at several levels (around 150-400 m), so the
city is three-dimensional: there is a second "ground" up there. Haze and scale should make the farthest ones fade
into the sky.

**The air is in use.** Quiet electric air taxis and cargo drones fly in organised corridors high above the streets,
along the line of the old roads and the river, and dock at ports on the towers. From the street they are small moving
shapes and lights catching the sun, with a faint hum, never swooping low over the heritage core. Small drones are
also visible tending the tower gardens.

**Robots are ordinary.** General-purpose robots have been part of daily life for generations, the way cars were for
the 20th century, so nobody looks at them. Several kinds share the street with people:
- humanoid service robots carrying things, sweeping, tending planting and serving at cafés: soft-covered, muted
  ceramic or fabric finishes, moving with calm efficiency, not menace or chrome;
- heritage maintenance robots: one or two working on the Portland stone on cable rigs or small lifts, cleaning and
  repairing carvings, because preserving the old core is a permanent job;
- quadruped porters and low delivery bots moving goods on the street;
- a few people using powered exoskeleton assists for walking or carrying.
Roughly one robot to every five to ten people.

**The streets belong to people.** There are no private vehicles. The surface is level, shared stone (granite setts
and big worn slabs) with drainage channels; besides walkers there are cyclists, small autonomous passenger pods
moving at walking pace on guided lanes, and the robots above. There are benches, drinking fountains, cafés with
tables outside, and dense planting.

**The climate is hotter.** London in 2300 is plausibly 3-4C warmer than pre-industrial, with summers like southern
France's today. The City has adapted with far more trees (centuries-old London planes, plus holm oak, stone pine,
olive and cork oak), tensioned shade canopies high across the narrower streets, pale high-albedo paving, misting and
water. The Walbrook, the buried Roman-era river under Bank, is open again as a narrow stone channel near Mansion House.
Bank sits on a hill about 12-15 m up, so the higher sea is out of sight.

**Heritage survives, cared for.** The Bank of England (probably a public building or museum now), the Royal Exchange,
Mansion House, No 1 Poultry, St Mary-le-Bow and St Paul's all stand, 300 years more weathered: rain-streaked and
sooty Portland stone, newer replacement stones, worn steps, copper and bronze patina, lichen. Within the precinct,
newer infill is mid-rise and respectful in scale, but clearly of 2300 in its materials and detail.

**Information lives on surfaces and in eyewear.** Most information is personal (eyewear, implants), so there are
almost no billboards. What exists in public is subtle: wayfinding glowing faintly in the paving, programmable glass
that shows slow, low-contrast content, small status lights on robots and pods. No floating holograms.

**People are of their time.** A busy summer morning: people walking, sitting and talking, dressed in light, technical
fabrics cut differently from ours, with hats and parasols; many wearing slim eyewear; some with visible wearables.
Diverse in every way.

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
