-- TierPack.luau
-- Clean procedural Roblox Luau blockpack for `tycoon_luau_blockpack`.
-- Generates 10 distinct, fully connected, Z-fight-free presets (2 per tier, Tiers 1-5).
--
-- Structural invariants:
--   * Every vertical stack derives y = supportTopY + sy * 0.5 (zero floating air gaps).
--   * Stacked Block tiers step horizontal widths/depths by >= 0.15 studs (zero coplanar Z-fight).
--   * All cardinal port pads overlap the main deck edge cleanly at a stepped top elevation.
--   * Every grapple anchor rig (Tiers 4-5) connects continuously via collidable steel to the deck.
--   * Landings and sockets maintain >= 3.0 studs horizontal clearance and >= 8.0 studs headroom.

local function newPreset(id, name, tier)
	return {
		id = id,
		name = name,
		tier = tier,
		parts = {},
		sockets = {},
		landing = { 0, 1.0, 17.5 },
	}
end

local function addPart(preset, x, y, z, sx, sy, sz, mat, shape, rot, collidable)
	local pt = {
		p = { x, y, z },
		sz = { sx, sy, sz },
		m = mat,
	}
	if shape and shape ~= "Block" then
		pt.s = shape
	end
	if rot then
		pt.r = rot
	end
	if collidable == false then
		pt.c = false
	end
	table.insert(preset.parts, pt)
	return y + sy * 0.5
end

local function addBoxOn(preset, x, baseY, z, sx, sy, sz, mat, rot, collidable)
	return addPart(preset, x, baseY + sy * 0.5, z, sx, sy, sz, mat, "Block", rot, collidable)
end

local function addCylOn(preset, x, baseY, z, d, h, mat, collidable)
	return addPart(preset, x, baseY + h * 0.5, z, d, h, d, mat, "Cyl", nil, collidable)
end

local function addBallOn(preset, x, baseY, z, d, mat, collidable)
	return addPart(preset, x, baseY + d * 0.5, z, d, d, d, mat, "Ball", nil, collidable)
end

local function addWedgeOn(preset, x, baseY, z, sx, sy, sz, mat, rot, collidable)
	return addPart(preset, x, baseY + sy * 0.5, z, sx, sy, sz, mat, "Wedge", rot, collidable)
end

local function addWedgeButtress(preset, attachX, attachZ, baseY, dirX, dirZ, w, h, d, mat)
	local cx = attachX + dirX * (d * 0.5)
	local cz = attachZ + dirZ * (d * 0.5)
	local rot = nil
	if dirZ == -1 then
		rot = { 0, 0, 0 }
	elseif dirZ == 1 then
		rot = { 0, 180, 0 }
	elseif dirX == 1 then
		rot = { 0, -90, 0 }
	elseif dirX == -1 then
		rot = { 0, 90, 0 }
	end
	return addWedgeOn(preset, cx, baseY, cz, w, h, d, mat, rot, true)
end

local function addDeckAndPorts(preset, deckMat, padMat, arrowMat, accentMat)
	-- Main deck: 44x2x44 centered at (0, -1, 0), top surface exactly at y = 0.0.
	local deckTop = addBoxOn(preset, 0, -2.0, 0, 44.0, 2.0, 44.0, deckMat)

	-- Cardinal port pads stepped slightly below deckTop (-0.10) with 0.10 stud solid
	-- overlap into the deck perimeter (+-21.9 to +-22.0) to ensure connectivity without Z-fight.
	local ports = {
		{ x = 0, z = -28.0, sx = 10.0, sz = 12.2, ax = 0, az = -1, rot = { 0, 180, 0 } },
		{ x = 0, z = 28.0, sx = 10.0, sz = 12.2, ax = 0, az = 1, rot = { 0, 0, 0 } },
		{ x = 28.0, z = 0, sx = 12.2, sz = 10.0, ax = 1, az = 0, rot = { 0, 90, 0 } },
		{ x = -28.0, z = 0, sx = 12.2, sz = 10.0, ax = -1, az = 0, rot = { 0, -90, 0 } },
	}
	for _, pt in ipairs(ports) do
		local padTop = addBoxOn(preset, pt.x, -1.7, pt.z, pt.sx, 1.6, pt.sz, padMat)
		-- Inward-pointing diegetic Wedge arrow flush on padTop (height 0.24 <= 1.2 clear).
		local arrowX = pt.ax * 25.8
		local arrowZ = pt.az * 25.8
		addWedgeOn(preset, arrowX, padTop, arrowZ, 3.2, 0.24, 2.6, arrowMat, pt.rot, true)
		-- Glowing emissive accent bar behind the arrow wedge (no overlap).
		local barX = pt.ax * 30.8
		local barZ = pt.az * 30.8
		if pt.ax == 0 then
			addBoxOn(preset, barX, padTop, barZ, 4.6, 0.18, 1.0, accentMat, nil, false)
		else
			addBoxOn(preset, barX, padTop, barZ, 1.0, 0.18, 4.6, accentMat, nil, false)
		end
	end

	return deckTop
end

local function addSteppedPillar(preset, x, baseY, z, w, totalH, shaftMat, trimMat, capMat)
	local plinthH = 0.8
	local neckH = 0.35
	local capH = 0.45
	local shaftH = totalH - plinthH - neckH * 2 - capH
	if shaftH < 1.0 then
		shaftH = 1.0
	end
	local t1 = addBoxOn(preset, x, baseY, z, w + 0.8, plinthH, w + 0.8, trimMat)
	local t2 = addBoxOn(preset, x, t1, z, w + 0.35, neckH, w + 0.35, capMat)
	local t3 = addBoxOn(preset, x, t2, z, w, shaftH, w, shaftMat)
	local t4 = addBoxOn(preset, x, t3, z, w + 0.30, neckH, w + 0.30, trimMat)
	local t5 = addBoxOn(preset, x, t4, z, w + 0.70, capH, w + 0.70, capMat)
	return t5
end

local function addLanternPost(preset, x, baseY, z, postH, baseMat, poleMat, trimMat)
	local t1 = addBoxOn(preset, x, baseY, z, 1.6, 0.6, 1.6, baseMat)
	local t2 = addCylOn(preset, x, t1, z, 0.48, postH, poleMat, true)
	local t3 = addBoxOn(preset, x, t2, z, 0.95, 0.25, 0.95, trimMat)
	-- Seat emissive Ball globe slightly into collar and cap slightly onto globe for zero gaps.
	local globeD = 0.92
	local globeTop = addBallOn(preset, x, t3 - 0.04, z, globeD, "lantern", false)
	local capTop = addBoxOn(preset, x, globeTop - 0.04, z, 1.15, 0.24, 1.15, trimMat, nil, false)
	return capTop
end

local function addAnchorRig(preset, mastX, mastZ, mastTopY, armLen, dirX, dirZ, steelMat, trimMat)
	-- Solid collidable collar seated flush on mastTopY.
	local collarH = 0.8
	local collarTop = addBoxOn(preset, mastX, mastTopY, mastZ, 1.8, collarH, 1.8, trimMat, nil, true)
	-- Cantilever arm embedded 0.4 studs into collar horizontally; strictly thinner vertically
	-- and horizontally than the collar so no faces are coplanar.
	local armH = 0.60
	local armW = 0.85
	local armBaseY = mastTopY + 0.10
	local armCx = mastX + dirX * (armLen * 0.5 + 0.3)
	local armCz = mastZ + dirZ * (armLen * 0.5 + 0.3)
	local armTop
	if dirX ~= 0 then
		armTop = addBoxOn(preset, armCx, armBaseY, armCz, armLen + 0.6, armH, armW, steelMat, nil, true)
	else
		armTop = addBoxOn(preset, armCx, armBaseY, armCz, armW, armH, armLen + 0.6, steelMat, nil, true)
	end
	-- Grapple anchor cube seated flush on top of cantilever arm tip.
	local ancX = mastX + dirX * (armLen + 0.1)
	local ancZ = mastZ + dirZ * (armLen + 0.1)
	local ancTop = addBoxOn(preset, ancX, armTop, ancZ, 1.5, 1.5, 1.5, "anchor", nil, true)
	return math.max(collarTop, ancTop)
end

local function addPlanter(preset, x, baseY, z, w, boxMat, leafMat)
	local t1 = addBoxOn(preset, x, baseY, z, w, 1.0, w, boxMat)
	local t2 = addBoxOn(preset, x, t1, z, w + 0.35, 0.3, w + 0.35, "stone")
	local bushTop = addBallOn(preset, x, t2 - 0.1, z, w * 0.85, leafMat, false)
	return bushTop
end

local function addCrateCluster(preset, x, baseY, z, matCrate, matBarrel)
	local t1 = addBoxOn(preset, x, baseY, z, 2.2, 2.0, 2.2, matCrate)
	addBoxOn(preset, x, t1, z, 1.4, 1.3, 1.4, matCrate, { 0, 18, 0 }, true)
	addCylOn(preset, x + 2.0, baseY, z + 0.6, 1.5, 2.3, matBarrel, true)
end

local function addBollard(preset, x, baseY, z, baseMat, capMat)
	local t1 = addBoxOn(preset, x, baseY, z, 1.1, 0.55, 1.1, baseMat)
	addCylOn(preset, x, t1, z, 0.72, 1.35, capMat, true)
end

local function addBench(preset, x, baseY, z, legMat, seatMat)
	addBoxOn(preset, x - 1.2, baseY, z, 0.65, 0.9, 1.1, legMat)
	addBoxOn(preset, x + 1.2, baseY, z, 0.65, 0.9, 1.1, legMat)
	addBoxOn(preset, x, baseY + 0.9, z, 3.6, 0.35, 1.35, seatMat)
end

-- ============================================================================
-- TIER 1A: Timber Courtyard (~12.4 studs tall)
-- ============================================================================
local function buildTier1A()
	local P = newPreset("t1_timber_courtyard", "Timber Courtyard", 1)
	local y0 = addDeckAndPorts(P, "sand", "stone", "wood", "accent")

	-- Central stepped stone fountain shifted slightly north (center at z = -4).
	local fz = -4.0
	local ft1 = addBoxOn(P, 0, y0, fz, 10.6, 0.7, 10.6, "stone")
	local ft2 = addBoxOn(P, 0, ft1, fz, 8.8, 0.8, 8.8, "slate")
	addCylOn(P, 0, ft2, fz, 6.8, 0.25, "water", false)
	local sp1 = addCylOn(P, 0, ft2, fz, 1.8, 2.6, "stone", true)
	local sp2 = addCylOn(P, 0, sp1, fz, 2.8, 0.45, "slate", true)
	local sp3 = addCylOn(P, 0, sp2, fz, 0.6, 0.8, "wood", true)
	addBallOn(P, 0, sp3 - 0.05, fz, 1.35, "lantern", false)

	-- Four wedge buttresses seated flush against the fountain base.
	addWedgeButtress(P, 0, fz - 5.3, y0, 0, -1, 2.2, 1.1, 1.8, "stone")
	addWedgeButtress(P, 0, fz + 5.3, y0, 0, 1, 2.2, 1.1, 1.8, "stone")
	addWedgeButtress(P, 5.3, fz, y0, 1, 0, 2.2, 1.1, 1.8, "stone")
	addWedgeButtress(P, -5.3, fz, y0, -1, 0, 2.2, 1.1, 1.8, "stone")

	-- Four corner pergola pillars framing the courtyard (centered at z = -4).
	local px, pz1, pz2 = 10.0, -13.0, 5.0
	local capTop = 0
	for _, cx in ipairs({ -px, px }) do
		for _, cz in ipairs({ pz1, pz2 }) do
			capTop = addSteppedPillar(P, cx, y0, cz, 1.4, 9.2, "wood", "stone", "slate")
		end
	end
	-- Overhead pergola perimeter beams flush on capTop (narrower than 2.1 cap width).
	local beamTop = addBoxOn(P, 0, capTop, pz1, px * 2 + 1.2, 0.85, 1.2, "wood")
	addBoxOn(P, 0, capTop, pz2, px * 2 + 1.2, 0.85, 1.2, "wood")
	-- Cross rafters stepped above the main beams for zero Z-fighting.
	addBoxOn(P, -px, beamTop, fz, 1.0, 0.75, (pz2 - pz1) + 1.0, "slate")
	addBoxOn(P, px, beamTop, fz, 1.0, 0.75, (pz2 - pz1) + 1.0, "slate")
	addBoxOn(P, 0, beamTop, fz, 1.0, 0.75, (pz2 - pz1) + 0.6, "wood")
	-- Central tie beam finial.
	local crownTop = addBoxOn(P, 0, beamTop + 0.75, fz, 2.4, 0.55, 2.4, "slate")
	addBallOn(P, 0, crownTop - 0.05, fz, 1.1, "wood", true)

	-- Entry-flanking south lantern posts & foreground courtyard planters.
	addLanternPost(P, -8.5, y0, 12.5, 4.2, "stone", "wood", "slate")
	addLanternPost(P, 8.5, y0, 12.5, 4.2, "stone", "wood", "slate")
	addPlanter(P, -14.5, y0, 8.0, 2.5, "wood", "leaf")
	addPlanter(P, 14.5, y0, 8.0, 2.5, "wood", "leaf")

	-- Open navigation apron in south plaza (clear >= 3.5 from all props).
	P.landing = { 0, 1.0, 14.5 }
	P.sockets = {
		{ -15.0, 0.2, -12.0 },
		{ 15.0, 0.2, -12.0 },
		{ -14.0, 0.2, 14.5 },
	}
	return P
end

-- ============================================================================
-- TIER 1B: Market Pavilion (~13.2 studs tall)
-- ============================================================================
local function buildTier1B()
	local P = newPreset("t1_market_pavilion", "Market Pavilion", 1)
	local y0 = addDeckAndPorts(P, "sand", "wood", "slate", "accent")

	-- Raised timber market platform shifted north.
	local cz = -6.0
	local platTop = addBoxOn(P, 0, y0, cz, 20.0, 0.7, 13.0, "wood")
	local trimTop = addBoxOn(P, 0, platTop, cz, 18.4, 0.25, 11.4, "stone")

	-- Four stepped support pillars on the raised platform corners.
	local pTop = 0
	for _, sx in ipairs({ -7.5, 7.5 }) do
		for _, sz in ipairs({ cz - 4.2, cz + 4.2 }) do
			pTop = addSteppedPillar(P, sx, trimTop, sz, 1.2, 7.6, "wood", "stone", "metal")
		end
	end
	-- Horizontal fascia beams flush on pillar caps.
	local bTop = addBoxOn(P, 0, pTop, cz - 4.2, 16.4, 0.8, 1.1, "wood")
	addBoxOn(P, 0, pTop, cz + 4.2, 16.4, 0.8, 1.1, "wood")
	-- Sloped twin-wedge awning roof stepped cleanly on fascia beams.
	local eaveTop = addBoxOn(P, 0, bTop, cz, 15.0, 0.55, 9.8, "slate")
	addWedgeOn(P, 0, eaveTop, cz - 2.4, 16.2, 2.2, 4.8, "wood", { 0, 0, 0 }, true)
	addWedgeOn(P, 0, eaveTop, cz + 2.4, 16.2, 2.2, 4.8, "slate", { 0, 180, 0 }, true)
	-- Ridge cap along roof peak with cylindrical weather finial.
	local ridgeTop = addBoxOn(P, 0, eaveTop + 2.2, cz, 16.8, 0.45, 1.1, "metal")
	local finTop = addCylOn(P, 0, ridgeTop, cz, 0.7, 0.9, "wood", true)
	addBallOn(P, 0, finTop - 0.04, cz, 0.8, "lantern", false)

	-- Market counter & stall accents inside the pavilion.
	local cntTop = addBoxOn(P, 0, trimTop, cz - 1.5, 10.0, 2.4, 2.2, "wood")
	addBoxOn(P, 0, cntTop, cz - 1.5, 10.6, 0.35, 2.7, "stone")
	addCylOn(P, -2.5, cntTop + 0.35, cz - 1.5, 1.1, 1.0, "metal", true)
	addBallOn(P, 2.5, cntTop + 0.35, cz - 1.5, 0.95, "leaf", false)

	-- Side props: crate/barrel clusters & planter boxes.
	addCrateCluster(P, -13.5, y0, -8.5, "wood", "metal")
	addCrateCluster(P, 12.0, y0, -8.5, "wood", "slate")
	addPlanter(P, -12.5, y0, 3.0, 2.6, "wood", "leaf")
	addPlanter(P, 12.5, y0, 3.0, 2.6, "wood", "leaf")

	-- Diagonal lantern posts & southern market entry accents.
	addLanternPost(P, -15.5, y0, -15.5, 4.6, "stone", "metal", "slate")
	addLanternPost(P, 15.5, y0, 11.5, 4.6, "stone", "metal", "slate")
	addBollard(P, -5.5, y0, 11.5, "stone", "wood")
	addBollard(P, 5.5, y0, 11.5, "stone", "wood")
	addBench(P, -10.5, y0, 11.5, "stone", "wood")

	P.landing = { 0, 1.0, 11.5 }
	P.sockets = {
		{ 14.0, 0.2, -15.5 },
		{ -16.0, 0.2, 15.5 },
		{ 10.5, 0.2, 16.5 },
	}
	return P
end

-- ============================================================================
-- TIER 2A: Canal Arcade (~18.0 studs tall)
-- ============================================================================
local function buildTier2A()
	local P = newPreset("t2_canal_arcade", "Canal Arcade", 2)
	local y0 = addDeckAndPorts(P, "stone", "slate", "gold", "accent")

	-- Two flanking shallow water channels running N-S at x = +-11.5 (z = -15..3).
	for _, cx in ipairs({ -11.5, 11.5 }) do
		local cBase = addBoxOn(P, cx, y0, -6.0, 5.2, 0.45, 18.0, "slate")
		addBoxOn(P, cx, cBase, -6.0, 3.8, 0.25, 16.6, "water", nil, false)
	end

	-- Stepped stone colonnade plinth bridging the central arcade.
	local az = -6.0
	local pBase = addBoxOn(P, 0, y0, az, 16.0, 0.85, 11.0, "stone")
	local pStep = addBoxOn(P, 0, pBase, az, 14.0, 0.45, 9.2, "slate")

	-- 6 colonnade pillars (3 north row, 3 south row).
	local colTop = 0
	for _, cx in ipairs({ -5.5, 0.0, 5.5 }) do
		for _, cz in ipairs({ az - 3.6, az + 3.6 }) do
			colTop = addSteppedPillar(P, cx, pStep, cz, 1.3, 9.6, "stone", "slate", "metal")
		end
	end
	-- Continuous longitudinal lintels flush on pillar caps.
	local linTop = addBoxOn(P, 0, colTop, az - 3.6, 13.0, 1.0, 1.25, "slate")
	addBoxOn(P, 0, colTop, az + 3.6, 13.0, 1.0, 1.25, "slate")
	-- Cross tie beams stepped above lintels.
	local tieTop = addBoxOn(P, -5.5, linTop, az, 1.15, 0.85, 8.6, "metal")
	addBoxOn(P, 0.0, linTop, az, 1.15, 0.85, 8.6, "metal")
	addBoxOn(P, 5.5, linTop, az, 1.15, 0.85, 8.6, "metal")

	-- Upper clerestory deck, pitched wedge parapets, and central spire finial.
	local roofTop = addBoxOn(P, 0, tieTop, az, 12.2, 0.8, 7.6, "stone")
	addWedgeOn(P, 0, roofTop, az - 2.0, 11.4, 2.1, 3.4, "slate", { 0, 0, 0 }, true)
	addWedgeOn(P, 0, roofTop, az + 2.0, 11.4, 2.1, 3.4, "slate", { 0, 180, 0 }, true)
	local pedTop = addBoxOn(P, 0, roofTop + 2.1, az, 3.4, 0.7, 3.4, "metal")
	local spTop = addCylOn(P, 0, pedTop, az, 1.1, 1.8, "gold", true)
	addBallOn(P, 0, spTop - 0.05, az, 1.15, "lantern", false)

	-- Outer wedge buttresses anchored on N/S faces of colonnade plinth (clear of E/W canals).
	addWedgeButtress(P, 0, az - 5.5, y0, 0, -1, 3.0, 1.4, 2.0, "stone")
	addWedgeButtress(P, 0, az + 5.5, y0, 0, 1, 3.0, 1.4, 2.0, "stone")

	-- South canal-head lantern posts & foreground walkway accents.
	addLanternPost(P, -11.5, y0, 6.5, 5.4, "slate", "metal", "gold")
	addLanternPost(P, 11.5, y0, 6.5, 5.4, "slate", "metal", "gold")
	addBollard(P, -8.5, y0, 13.5, "slate", "gold")
	addBollard(P, 8.5, y0, 13.5, "slate", "gold")
	addPlanter(P, -17.5, y0, 12.5, 2.6, "stone", "leaf")
	addPlanter(P, 17.5, y0, 12.5, 2.6, "stone", "leaf")

	P.landing = { -3.0, 1.0, 16.5 }
	P.sockets = {
		{ -18.0, 0.2, -4.5 },
		{ 18.0, 0.2, -4.5 },
		{ 3.5, 0.2, 17.0 },
	}
	return P
end

-- ============================================================================
-- TIER 2B: Garden Rotunda (~19.2 studs tall)
-- ============================================================================
local function buildTier2B()
	local P = newPreset("t2_garden_rotunda", "Garden Rotunda", 2)
	local y0 = addDeckAndPorts(P, "sand", "stone", "gold", "accent")

	local cz = -5.0
	-- Layered circular stone rotunda podium.
	local r1 = addCylOn(P, 0, y0, cz, 16.0, 0.75, "stone", true)
	local r2 = addCylOn(P, 0, r1, cz, 13.6, 0.65, "slate", true)
	local r3 = addCylOn(P, 0, r2, cz, 11.4, 0.45, "sand", true)

	-- Six ring columns arranged evenly around radius 4.6.
	local colTop = 0
	for i = 0, 5 do
		local ang = math.rad(i * 60 + 30)
		local cx = math.cos(ang) * 4.6
		local pz = cz + math.sin(ang) * 4.6
		local bTop = addCylOn(P, cx, r3, pz, 1.4, 0.7, "slate", true)
		local sTop = addCylOn(P, cx, bTop, pz, 0.95, 8.2, "wood", true)
		colTop = addBoxOn(P, cx, sTop, pz, 1.5, 0.55, 1.5, "gold")
	end

	-- Central glowing garden urn inside the rotunda.
	local u1 = addCylOn(P, 0, r3, cz, 2.6, 1.1, "stone", true)
	local u2 = addCylOn(P, 0, u1, cz, 1.8, 0.8, "gold", true)
	addBallOn(P, 0, u2 - 0.05, cz, 1.4, "lantern", false)

	-- Overhead cylindrical entablature ring + stepped wedge canopy roof.
	local ring1 = addCylOn(P, 0, colTop, cz, 11.6, 0.9, "slate", true)
	local ring2 = addCylOn(P, 0, ring1, cz, 9.6, 0.8, "wood", true)
	local capPlate = addBoxOn(P, 0, ring2, cz, 7.6, 0.7, 7.6, "slate")
	addWedgeOn(P, 0, capPlate, cz - 2.0, 7.0, 2.2, 3.4, "wood", { 0, 0, 0 }, true)
	addWedgeOn(P, 0, capPlate, cz + 2.0, 7.0, 2.2, 3.4, "wood", { 0, 180, 0 }, true)
	local finBase = addCylOn(P, 0, capPlate + 2.2, cz, 2.2, 1.0, "gold", true)
	addBallOn(P, 0, finBase - 0.05, cz, 1.6, "lantern", false)

	-- Four corner topiary planters framing the rotunda.
	for _, px in ipairs({ -12.5, 12.5 }) do
		for _, pz in ipairs({ -13.5, 3.5 }) do
			addPlanter(P, px, y0, pz, 2.8, "wood", "leaf")
		end
	end

	-- Diagonal lantern posts & southern garden benches.
	addLanternPost(P, -16.0, y0, -14.5, 5.0, "stone", "wood", "gold")
	addLanternPost(P, 16.0, y0, 10.5, 5.0, "stone", "wood", "gold")
	addBench(P, -6.5, y0, 10.5, "stone", "wood")
	addBench(P, 6.5, y0, 10.5, "stone", "wood")

	P.landing = { 13.5, 1.0, 16.0 }
	P.sockets = {
		{ -15.0, 0.2, 11.5 },
		{ 16.5, 0.2, -6.5 },
	}
	return P
end

-- ============================================================================
-- TIER 3A: Foundry Gantry (~24.2 studs tall)
-- ============================================================================
local function buildTier3A()
	local P = newPreset("t3_foundry_gantry", "Foundry Gantry", 3)
	local y0 = addDeckAndPorts(P, "slate", "dark", "gold", "accent")

	local cz = -6.0
	-- Heavy stepped foundry foundation pad.
	local fBase = addBoxOn(P, 0, y0, cz, 20.0, 1.0, 14.0, "dark")
	local fDeck = addBoxOn(P, 0, fBase, cz, 18.2, 0.5, 12.2, "stone")

	-- Four heavy steel gantry legs supporting twin high cross-beams.
	local legTop = 0
	for _, lx in ipairs({ -7.2, 7.2 }) do
		for _, lz in ipairs({ cz - 4.0, cz + 4.0 }) do
			legTop = addSteppedPillar(P, lx, fDeck, lz, 1.8, 15.5, "steel", "dark", "metal")
		end
	end
	-- East-west crane rail beams flush on leg caps.
	local railTop = addBoxOn(P, 0, legTop, cz - 4.0, 16.6, 1.2, 1.5, "dark")
	addBoxOn(P, 0, legTop, cz + 4.0, 16.6, 1.2, 1.5, "dark")
	-- North-south trolley bridge beams stepped above rail beams.
	local brTop = addBoxOn(P, -2.6, railTop, cz, 1.35, 1.0, 9.6, "steel")
	addBoxOn(P, 2.6, railTop, cz, 1.35, 1.0, 9.6, "steel")
	-- Trolley hoist housing seated flush on bridge beams.
	local hoTop = addBoxOn(P, 0, brTop, cz, 6.2, 2.0, 3.6, "metal")
	local drumTop = addCylOn(P, 0, hoTop, cz, 2.4, 1.4, "gold", true)
	addBallOn(P, 0, drumTop - 0.05, cz, 1.1, "lantern", false)

	-- Central furnace core & tapered cylindrical smokestack on the rear deck.
	local fur1 = addBoxOn(P, 0, fDeck, cz - 1.0, 6.4, 3.6, 5.2, "dark")
	local fur2 = addBoxOn(P, 0, fur1, cz - 1.0, 5.0, 1.8, 3.8, "steel")
	addBoxOn(P, 0, fur2, cz - 1.0, 3.2, 0.7, 2.0, "accent", nil, false)
	-- Smokestack beside furnace connected directly to fDeck.
	local sk1 = addCylOn(P, 5.0, fDeck, cz + 0.5, 3.0, 4.5, "dark", true)
	local sk2 = addCylOn(P, 5.0, sk1, cz + 0.5, 2.4, 5.0, "steel", true)
	local sk3 = addCylOn(P, 5.0, sk2, cz + 0.5, 2.8, 0.6, "metal", true)
	addCylOn(P, 5.0, sk3, cz + 0.5, 2.0, 1.8, "dark", true)

	-- Wedge armor buttresses anchored solidly against foundation edges.
	addWedgeButtress(P, -10.0, cz, y0, -1, 0, 4.0, 2.4, 2.6, "dark")
	addWedgeButtress(P, 10.0, cz, y0, 1, 0, 4.0, 2.4, 2.6, "dark")
	addWedgeButtress(P, 0, cz - 7.0, y0, 0, -1, 4.6, 2.2, 2.6, "slate")

	-- South entry-flanking industrial lantern posts & foreground staging props.
	addLanternPost(P, -9.5, y0, 12.5, 5.8, "dark", "steel", "gold")
	addLanternPost(P, 9.5, y0, 12.5, 5.8, "dark", "steel", "gold")
	addBollard(P, -5.0, y0, 14.5, "dark", "steel")
	addBollard(P, 5.0, y0, 14.5, "dark", "steel")
	addCrateCluster(P, -14.5, y0, 8.5, "wood", "metal")

	P.landing = { 14.5, 1.0, 9.5 }
	P.sockets = {
		{ -16.5, 0.2, -6.0 },
		{ 16.5, 0.2, -13.0 },
		{ 0.0, 0.2, 16.5 },
	}
	return P
end

-- ============================================================================
-- TIER 3B: Clocktower Gate (~25.8 studs tall)
-- ============================================================================
local function buildTier3B()
	local P = newPreset("t3_clocktower_gate", "Clocktower Gate", 3)
	local y0 = addDeckAndPorts(P, "stone", "slate", "gold", "accent")

	local cz = -6.5
	-- Twin gate piers flanking a generous central archway.
	local pierTop = 0
	for _, px in ipairs({ -5.6, 5.6 }) do
		local p1 = addBoxOn(P, px, y0, cz, 5.2, 1.6, 7.6, "slate")
		local p2 = addBoxOn(P, px, p1, cz, 4.4, 8.8, 6.6, "stone")
		pierTop = addBoxOn(P, px, p2, cz, 5.0, 0.9, 7.2, "dark")
	end
	-- Archway outer wedge buttresses.
	addWedgeButtress(P, -8.2, cz, y0, -1, 0, 3.6, 3.0, 2.4, "slate")
	addWedgeButtress(P, 8.2, cz, y0, 1, 0, 3.6, 3.0, 2.4, "slate")

	-- Bridge lintel spanning across both piers.
	local br1 = addBoxOn(P, 0, pierTop, cz, 14.8, 1.6, 6.0, "stone")
	local br2 = addBoxOn(P, 0, br1, cz, 13.0, 0.75, 5.2, "dark")

	-- Stacked belfry clock chamber rising cleanly at the center.
	local ck1 = addBoxOn(P, 0, br2, cz, 7.4, 5.8, 5.4, "stone")
	local ck2 = addBoxOn(P, 0, ck1, cz, 8.2, 0.85, 6.2, "slate")
	-- Vertical round glowing clock dials mounted flush on the north and south faces of ck1 (z = cz +- 2.7).
	local chamberHalfZ = 2.7
	addPart(P, 0, br2 + 3.0, cz + (chamberHalfZ + 0.175), 2.8, 0.35, 2.8, "lantern", "Cyl", { 90, 0, 0 }, false)
	addPart(P, 0, br2 + 3.0, cz - (chamberHalfZ + 0.175), 2.8, 0.35, 2.8, "lantern", "Cyl", { 90, 0, 0 }, false)

	-- Gabled wedge roof crown & tapered golden spire.
	addWedgeOn(P, 0, ck2, cz - 1.5, 7.6, 2.6, 2.9, "dark", { 0, 0, 0 }, true)
	addWedgeOn(P, 0, ck2, cz + 1.5, 7.6, 2.6, 2.9, "dark", { 0, 180, 0 }, true)
	local spBase = addBoxOn(P, 0, ck2 + 2.6, cz, 2.6, 1.2, 2.6, "metal")
	local spMid = addCylOn(P, 0, spBase, cz, 1.2, 2.4, "gold", true)
	addBallOn(P, 0, spMid - 0.05, cz, 1.35, "lantern", false)

	-- Entry-flanking lantern posts & forecourt stone benches/bollards.
	addLanternPost(P, -7.5, y0, 11.5, 5.2, "slate", "dark", "gold")
	addLanternPost(P, 7.5, y0, 11.5, 5.2, "slate", "dark", "gold")
	addBench(P, -14.0, y0, 8.5, "slate", "stone")
	addBench(P, 14.0, y0, 8.5, "slate", "stone")
	addBollard(P, -13.5, y0, 14.5, "slate", "gold")
	addBollard(P, 13.5, y0, 14.5, "slate", "gold")

	P.landing = { 0, 1.0, 9.5 }
	P.sockets = {
		{ -15.5, 0.2, -15.5 },
		{ 15.5, 0.2, -15.5 },
		{ 0.0, 0.2, 18.0 },
	}
	return P
end

-- ============================================================================
-- TIER 4A: Skybridge Bastion (~31.0 studs tall, 2 elevated grapple anchors)
-- ============================================================================
local function buildTier4A()
	local P = newPreset("t4_skybridge_bastion", "Skybridge Bastion", 4)
	local y0 = addDeckAndPorts(P, "slate", "dark", "steel", "accent")

	local cz = -6.0
	local towerXs = { -7.5, 7.5 }
	local towerTop = 0

	for _, tx in ipairs(towerXs) do
		local t1 = addBoxOn(P, tx, y0, cz, 8.2, 1.8, 8.2, "dark")
		local t2 = addBoxOn(P, tx, t1, cz, 6.8, 10.0, 6.8, "slate")
		local t3 = addBoxOn(P, tx, t2, cz, 7.4, 0.9, 7.4, "steel")
		local t4 = addBoxOn(P, tx, t3, cz, 5.8, 8.0, 5.8, "dark")
		towerTop = addBoxOn(P, tx, t4, cz, 6.4, 1.0, 6.4, "metal")
		-- Armor wedge glacis on outer side of each tower.
		local dirX = (tx < 0) and -1 or 1
		addWedgeButtress(P, tx + dirX * 4.1, cz, y0, dirX, 0, 4.4, 3.2, 2.8, "slate")
	end

	-- High skybridge truss spanning continuously across both towers.
	local brTop = addBoxOn(P, 0, towerTop, cz, 21.0, 1.4, 5.0, "steel")
	local parTop = addBoxOn(P, 0, brTop, cz, 19.6, 0.7, 4.0, "dark")
	-- Central radar / power core mounted on the skybridge with solid steel inner shaft.
	local rc1 = addCylOn(P, 0, parTop, cz, 4.2, 2.6, "metal", true)
	local rcCore = addCylOn(P, 0, rc1, cz, 1.2, 1.8, "steel", true)
	addCylOn(P, 0, rc1, cz, 2.8, 1.8, "glass", false)
	local rc3 = addCylOn(P, 0, rcCore, cz, 1.6, 1.2, "gold", true)
	addBallOn(P, 0, rc3 - 0.05, cz, 1.3, "lantern", false)

	-- Twin solid collidable upper masts rising from parTop over the tower ends of the skybridge.
	for _, tx in ipairs(towerXs) do
		local mastH = 4.2
		local mTop = addBoxOn(P, tx, parTop, cz, 2.2, mastH, 2.2, "steel", nil, true)
		local dirX = (tx < 0) and -1 or 1
		addAnchorRig(P, tx, cz, mTop, 3.6, dirX, 0, "steel", "metal")
	end

	-- Diagonal lantern posts & southern defense approach accents.
	addLanternPost(P, -16.0, y0, -14.5, 6.0, "dark", "steel", "gold")
	addLanternPost(P, 16.0, y0, 11.0, 6.0, "dark", "steel", "gold")
	addBollard(P, -6.0, y0, 11.5, "dark", "steel")
	addBollard(P, 6.0, y0, 11.5, "dark", "steel")
	addBoxOn(P, -11.5, y0, 11.5, 3.0, 0.7, 1.3, "slate")
	addBoxOn(P, 11.5, y0, 11.5, 3.0, 0.7, 1.3, "slate")

	P.landing = { -16.5, 1.0, 5.5 }
	P.sockets = {
		{ 15.5, 0.2, -15.0 },
		{ 0.0, 0.2, 16.0 },
	}
	return P
end

-- ============================================================================
-- TIER 4B: Observatory Spire (~32.6 studs tall, 2 elevated grapple anchors)
-- ============================================================================
local function buildTier4B()
	local P = newPreset("t4_observatory_spire", "Observatory Spire", 4)
	local y0 = addDeckAndPorts(P, "stone", "slate", "gold", "accent")

	local cz = -6.0
	-- Heavy stepped circular & octagonal-style podium.
	local p1 = addBoxOn(P, 0, y0, cz, 16.4, 1.8, 16.4, "slate")
	local p2 = addCylOn(P, 0, p1, cz, 14.0, 6.4, "stone", true)
	local p3 = addBoxOn(P, 0, p2, cz, 13.6, 1.1, 13.6, "dark")
	local p4 = addCylOn(P, 0, p3, cz, 11.2, 7.2, "slate", true)
	local collarTop = addBoxOn(P, 0, p4, cz, 12.2, 1.0, 12.2, "steel")

	-- Four splayed wedge buttresses anchored solidly around the podium base.
	addWedgeButtress(P, -8.2, cz, y0, -1, 0, 4.4, 3.4, 2.8, "stone")
	addWedgeButtress(P, 8.2, cz, y0, 1, 0, 4.4, 3.4, 2.8, "stone")
	addWedgeButtress(P, 0, cz - 8.2, y0, 0, -1, 4.4, 3.4, 2.8, "stone")
	addWedgeButtress(P, 0, cz + 8.2, y0, 0, 1, 4.4, 3.4, 2.8, "stone")

	-- Non-collidable glass observation dome seated cleanly on collarTop.
	addBallOn(P, 0, collarTop - 0.6, cz, 8.6, "glass", false)
	-- Solid interior beacon pedestal resting on collarTop (not on glass!).
	local pedTop = addCylOn(P, 0, collarTop, cz, 2.0, 4.2, "gold", true)
	addBallOn(P, 0, pedTop - 0.05, cz, 1.5, "lantern", false)

	-- Exterior SOLID COLLIDABLE steel rib masts rising straight from collarTop around
	-- the glass dome (never resting on glass!).
	local ribOffset = 5.1
	local ribTop = 0
	for _, rx in ipairs({ -ribOffset, ribOffset }) do
		ribTop = addBoxOn(P, rx, collarTop, cz, 1.5, 11.2, 1.5, "steel", nil, true)
	end
	-- Overhead steel crown arch tying both solid rib masts together above the glass dome.
	local archTop = addBoxOn(P, 0, ribTop, cz, ribOffset * 2 + 1.8, 0.9, 1.6, "dark", nil, true)
	for _, rx in ipairs({ -ribOffset, ribOffset }) do
		local dirX = (rx < 0) and -1 or 1
		addAnchorRig(P, rx, cz, archTop, 3.4, dirX, 0, "steel", "metal")
	end
	local spireTop = addCylOn(P, 0, archTop, cz, 1.2, 2.8, "gold", true)
	addBallOn(P, 0, spireTop - 0.05, cz, 0.95, "accent", false)

	-- South-flanking lantern posts & observatory entry accents.
	addLanternPost(P, -11.5, y0, 13.5, 5.8, "slate", "steel", "gold")
	addLanternPost(P, 11.5, y0, 13.5, 5.8, "slate", "steel", "gold")
	addPlanter(P, -15.5, y0, 6.0, 2.6, "slate", "leaf")
	addPlanter(P, 15.5, y0, 6.0, 2.6, "slate", "leaf")
	addBollard(P, -6.0, y0, 15.5, "stone", "gold")
	addBollard(P, 6.0, y0, 15.5, "stone", "gold")

	P.landing = { 16.0, 1.0, -5.5 }
	P.sockets = {
		{ -16.5, 0.2, -13.5 },
		{ 16.5, 0.2, 15.5 },
		{ -16.0, 0.2, 16.5 },
	}
	return P
end

-- ============================================================================
-- TIER 5A: Orbital Spire (~37.8 studs tall, 2 elevated grapple anchors)
-- ============================================================================
local function buildTier5A()
	local P = newPreset("t5_orbital_spire", "Orbital Spire", 5)
	local y0 = addDeckAndPorts(P, "dark", "slate", "gold", "accent")

	local cz = -6.0
	-- Monumental stepped launch citadel plinth.
	local b1 = addBoxOn(P, 0, y0, cz, 18.0, 2.0, 18.0, "slate")
	local b2 = addBoxOn(P, 0, b1, cz, 16.0, 1.6, 16.0, "dark")
	local c1 = addCylOn(P, 0, b2, cz, 10.6, 7.6, "steel", true)
	local r1 = addBoxOn(P, 0, c1, cz, 11.4, 1.2, 11.4, "gold")
	local c2 = addCylOn(P, 0, r1, cz, 8.2, 8.4, "dark", true)
	local r2 = addBoxOn(P, 0, c2, cz, 9.0, 1.1, 9.0, "metal")
	local c3 = addCylOn(P, 0, r2, cz, 5.8, 8.8, "steel", true)
	local r3 = addBoxOn(P, 0, c3, cz, 6.8, 1.0, 6.8, "gold")
	local coreShaft = addCylOn(P, 0, r3, cz, 1.3, 4.0, "steel", true)
	addCylOn(P, 0, r3, cz, 3.6, 4.0, "glass", false)
	local tipTop = addCylOn(P, 0, coreShaft, cz, 1.8, 2.6, "gold", true)
	addBallOn(P, 0, tipTop - 0.05, cz, 1.9, "lantern", false)

	-- Four massive wedge thrust buttresses anchored solidly against b1 outer faces.
	addWedgeButtress(P, -9.0, cz, y0, -1, 0, 5.2, 6.8, 3.8, "dark")
	addWedgeButtress(P, 9.0, cz, y0, 1, 0, 5.2, 6.8, 3.8, "dark")
	addWedgeButtress(P, 0, cz - 9.0, y0, 0, -1, 5.2, 6.8, 3.8, "slate")
	addWedgeButtress(P, 0, cz + 9.0, y0, 0, 1, 5.2, 6.8, 3.8, "slate")

	-- Twin solid collidable side pylons bolted straight down to b2 clear of c1 and r1.
	local pylonX = 6.9
	local pylonW = 1.8
	local pLeftTop = addBoxOn(P, -pylonX, b2, cz, pylonW, 19.6, pylonW, "steel", nil, true)
	addAnchorRig(P, -pylonX, cz, pLeftTop, 3.8, -1, 0, "steel", "metal")

	local pRightTop = addBoxOn(P, pylonX, b2, cz, pylonW, 25.0, pylonW, "steel", nil, true)
	addAnchorRig(P, pylonX, cz, pRightTop, 3.8, 1, 0, "steel", "metal")

	-- Flush radial tie-beams bracing both pylons to gold ring r1 (|x|=5.70..6.00) and ring r2 (|x|=4.50..6.00).
	addBoxOn(P, -5.85, c1 + 0.2, cz, 0.30, 0.8, 1.0, "metal", nil, true)
	addBoxOn(P, 5.85, c1 + 0.2, cz, 0.30, 0.8, 1.0, "metal", nil, true)
	addBoxOn(P, -5.25, c2 + 0.2, cz, 1.50, 0.7, 0.9, "steel", nil, true)
	addBoxOn(P, 5.25, c2 + 0.2, cz, 1.50, 0.7, 0.9, "steel", nil, true)

	-- Glowing orbital beacon collars around tier rings (flush on solid structural rings).
	addBoxOn(P, 0, r1, cz - 5.2, 4.4, 0.55, 0.8, "accent", nil, false)
	addBoxOn(P, 0, r1, cz + 5.2, 4.4, 0.55, 0.8, "accent", nil, false)
	addBoxOn(P, 0, r2, cz - 4.0, 3.6, 0.55, 0.7, "lantern", nil, false)
	addBoxOn(P, 0, r2, cz + 4.0, 3.6, 0.55, 0.7, "lantern", nil, false)

	-- Diagonal lantern posts & southern launch corridor bollards.
	addLanternPost(P, -16.5, y0, 13.5, 6.2, "dark", "steel", "gold")
	addLanternPost(P, 16.5, y0, -15.5, 6.2, "dark", "steel", "gold")
	addBollard(P, -5.5, y0, 14.5, "dark", "steel")
	addBollard(P, 5.5, y0, 14.5, "dark", "steel")
	addBoxOn(P, -11.5, y0, 13.5, 2.8, 0.65, 1.2, "slate")

	P.landing = { 0, 1.0, 15.5 }
	P.sockets = {
		{ -16.0, 0.2, -15.0 },
		{ 16.5, 0.2, 12.5 },
	}
	return P
end

-- ============================================================================
-- TIER 5B: Citadel Triarch (~39.6 studs tall, 3 elevated grapple anchors)
-- ============================================================================
local function buildTier5B()
	local P = newPreset("t5_citadel_triarch", "Citadel Triarch", 5)
	local y0 = addDeckAndPorts(P, "dark", "slate", "gold", "accent")

	local cz = -6.0
	-- Stepped triangular bastion podium with recessed water moat strip.
	local p1 = addBoxOn(P, 0, y0, cz, 20.0, 1.6, 17.0, "slate")
	local p2 = addBoxOn(P, 0, p1, cz, 17.6, 1.0, 14.6, "dark")
	addCylOn(P, 0, p2, cz + 1.0, 5.2, 0.25, "water", false)

	-- Three monumental pylon towers rising cleanly from p2 in a triangle.
	local towers = {
		{ x = -6.2, z = cz + 3.0, h = 23.0, dx = -1, dz = 0 },
		{ x = 6.2, z = cz + 3.0, h = 23.0, dx = 1, dz = 0 },
		{ x = 0.0, z = cz - 4.2, h = 29.0, dx = 0, dz = -1 },
	}
	local frontTop = 0
	local rearCap = 0
	for _, t in ipairs(towers) do
		local base = addBoxOn(P, t.x, p2, t.z, 4.4, 2.2, 4.4, "slate")
		local mid = addBoxOn(P, t.x, base, t.z, 3.6, t.h - 4.2, 3.6, "steel")
		local cap = addBoxOn(P, t.x, mid, t.z, 4.2, 1.0, 4.2, "gold")
		if t.z > cz then
			frontTop = cap
		else
			rearCap = cap
		end
	end

	-- High sky-bridge uniting the two front pylons cleanly at frontTop.
	local brTop = addBoxOn(P, 0, frontTop, cz + 3.0, 16.0, 1.1, 3.0, "dark", nil, true)
	-- Bolt front grapple anchor rigs cleanly on top of brTop (zero coplanar Z-fight).
	addAnchorRig(P, -6.2, cz + 3.0, brTop, 3.6, -1, 0, "steel", "metal")
	addAnchorRig(P, 6.2, cz + 3.0, brTop, 3.6, 1, 0, "steel", "metal")
	-- Central crowning glass nexus orb mounted on a solid steel pedestal over the bridge.
	local nx1 = addCylOn(P, 0, brTop, cz + 3.0, 3.0, 1.8, "gold", true)
	local nx2 = addBallOn(P, 0, nx1 - 0.05, cz + 3.0, 2.8, "glass", false)
	addBallOn(P, 0, nx2 - 0.4, cz + 3.0, 1.3, "lantern", false)

	-- Rear central spire pinnacle soaring to ~40 studs with rear grapple rig bolted on apexBase.
	local apexBase = addBoxOn(P, 0, rearCap, cz - 4.2, 2.8, 2.6, 2.8, "metal")
	addAnchorRig(P, 0.0, cz - 4.2, apexBase, 3.6, 0, -1, "steel", "metal")
	local apexCyl = addCylOn(P, 0, apexBase + 0.8, cz - 4.2, 1.6, 4.4, "gold", true)
	addBallOn(P, 0, apexCyl - 0.05, cz - 4.2, 1.8, "lantern", false)

	-- Diagonal wedge armor fins bracing the podium perimeter.
	addWedgeButtress(P, -10.0, cz, y0, -1, 0, 5.0, 3.8, 3.0, "dark")
	addWedgeButtress(P, 10.0, cz, y0, 1, 0, 5.0, 3.8, 3.0, "dark")
	addWedgeButtress(P, 0, cz - 8.5, y0, 0, -1, 5.6, 4.2, 3.2, "slate")

	-- Entry-flanking lantern posts & southern forecourt accents.
	addLanternPost(P, -10.5, y0, 12.5, 6.4, "dark", "steel", "gold")
	addLanternPost(P, 10.5, y0, 12.5, 6.4, "dark", "steel", "gold")
	addBollard(P, -15.5, y0, 9.5, "slate", "gold")
	addBollard(P, 15.5, y0, 9.5, "slate", "gold")
	addPlanter(P, -16.0, y0, 14.5, 2.6, "slate", "leaf")
	addPlanter(P, 16.0, y0, 14.5, 2.6, "slate", "leaf")

	P.landing = { -17.0, 1.0, -5.0 }
	P.sockets = {
		{ 16.5, 0.2, -5.5 },
		{ -4.5, 0.2, 15.5 },
		{ 4.5, 0.2, 15.5 },
	}
	return P
end

return {
	buildTier1A(),
	buildTier1B(),
	buildTier2A(),
	buildTier2B(),
	buildTier3A(),
	buildTier3B(),
	buildTier4A(),
	buildTier4B(),
	buildTier5A(),
	buildTier5B(),
}
