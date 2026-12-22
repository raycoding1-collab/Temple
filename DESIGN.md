# Hōrai-ji 蓬莱寺: design plan

**Idea.** In Japanese legend Mount Hōrai, the island of the immortals, rides on the
back of a giant sea turtle, and the palace there opens onto all four seasons at once
(*shihō-shiki*, 四方四季). This model takes both literally: a full Buddhist temple
compound on a living stone turtle, with a different season on each side.

**One motif, repeated.** *Kikkō* (亀甲), the hexagon of the tortoise shell: basalt columns,
roof-tile crests, ridge bands, lanterns and paving.

Units are metres, Z is up, the temple faces south (−Y).

## Site

| Zone | Where | Level | Contents |
|---|---|---|---|
| Sea | everywhere | 0 | open water, wake, mist |
| Turtle | head S, four flippers, tail N | 0–10 | plated head sculpted as one distance field, stone hide, moss on upper faces |
| Shell / cliffs | 82 × 68 m | 0–9 | rounded rim plates (marginal scutes), then hexagonal basalt columns |
| Lower terrace | SE | 4 | two-storey gate, lanterns, foot of the stair |
| Main court | centre | 9 | main hall, gravel garden, pond, bell tower |
| Pagoda terrace | NE | 11 | five-storey pagoda |
| Crag | NW | to 44 | basalt spires, snow, source of the waterfall |

Seasons: **east** spring (cherry), **south** summer (pine, bamboo, lotus),
**west** autumn (maple), **north** winter (snow).

## Buildings

1. **Main hall (hondō).** Five-bay core inside a lower pent-roof storey (*mokoshi*).
   Upper hip-and-gable (*irimoya*) roof, cusped *karahafu* gable over the entrance,
   veranda, lit interior with a gilded Buddha.
2. **Stage (butai).** Timber platform over the cliff on a *kakezukuri* lattice of
   posts and through-ties, after Kiyomizu-dera.
3. **Five-storey pagoda (gojū-no-tō).** Three bays square, each storey narrower than the last,
   gilt-bronze *sōrin* with nine rings, wind bells at every corner.
4. **Gate (rōmon).** Two storeys, three bays, giant paper lantern.
5. **Bell tower (shōrō).** Splayed posts, bronze bell with bosses, striking beam.
6. **Arched bridge (sori-bashi)** to a small "child turtle" that swims beside the parent and
   carries the far landing, stone lanterns, incense burner, moored boat.

## How each roof is made

Every roof is one parametric surface: a concave slope (*teri*) plus a lift field that turns up
the corners (*sori*). Everything at the eave is bent by the same field, so parts stay
in contact:

- round cover tiles and dished pan tiles, stepped course by course
- crest discs and drip tiles at the eave
- layered ridges, *onigawara* end tiles, *shibi* finials on the hall
- two tiers of rafters with painted ends, corner rafters, wind bells
- three-step bracket sets (*mitesaki*): bearing blocks, curved arms, tail rafters

## Outputs

- `.blend` scene with procedural Cycles materials, cameras and lighting
- `.glb` for real-time use, with instancing, and occlusion and lantern light baked per vertex
- still renders
- interactive browser viewer
