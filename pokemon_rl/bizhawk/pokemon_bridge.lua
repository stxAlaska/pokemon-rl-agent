local socket = require("socket")

local HOST = "127.0.0.1"
local PORT = 12345
local SAVE_STATE_PATH = "C:\\BizHawk\\States\\fire_red_start.State"
local FRAME_SKIP = 24

local PARTY_BASE = 0x02024284
local PARTY_STRUCT_SIZE = 0x64

local ACTION_MAP = {
    [0] = "A",
    [1] = "B",
    [2] = "Up",
    [3] = "Down",
    [4] = "Left",
    [5] = "Right",
    [6] = "Start",
    [7] = "Select",
    [8] = "WAIT",
}

local function read_party_slot(slot_index)
    local base = PARTY_BASE + (slot_index * PARTY_STRUCT_SIZE)
    return {
        hp = memory.read_u16_le(base + 0x38, "System Bus"),
        hm = memory.read_u16_le(base + 0x3A, "System Bus"),
        sp = memory.read_u16_le(base + 0x00, "System Bus"),
        lv = memory.read_u8(base + 0x54, "System Bus"),
        st = memory.read_u32_le(base + 0x50, "System Bus"),
    }
end

local function build_state_string()
    local parts = {}
    local party_size = memory.read_u8(0x02024029, "System Bus")
    table.insert(parts, string.format("psz=%d", party_size))

    for slot_index = 0, 5 do
        local slot = read_party_slot(slot_index)
        table.insert(parts, string.format("p%dhp=%d", slot_index, slot.hp))
        table.insert(parts, string.format("p%dhm=%d", slot_index, slot.hm))
        table.insert(parts, string.format("p%dsp=%d", slot_index, slot.sp))
        table.insert(parts, string.format("p%dlv=%d", slot_index, slot.lv))
        table.insert(parts, string.format("p%dst=%d", slot_index, slot.st))
    end

    table.insert(parts, string.format("bat=%d", memory.read_u32_le(0x02022ABC, "System Bus")))
    table.insert(parts, string.format("btp=%d", memory.read_u8(0x02022B05, "System Bus")))
    table.insert(parts, string.format("ehp=%d", memory.read_u16_le(0x02024304, "System Bus")))
    table.insert(parts, string.format("ehm=%d", memory.read_u16_le(0x02024308, "System Bus")))
    table.insert(parts, string.format("esp=%d", memory.read_u16_le(0x02024350, "System Bus")))
    table.insert(parts, string.format("elv=%d", memory.read_u8(0x020243C4, "System Bus")))
    table.insert(parts, string.format("map=%d", memory.read_u16_le(0x02036DFC, "System Bus")))
    table.insert(parts, string.format("px=%d", memory.read_u32_le(0x02036E00, "System Bus")))
    table.insert(parts, string.format("py=%d", memory.read_u32_le(0x02036E04, "System Bus")))
    table.insert(parts, string.format("bdg=%d", memory.read_u8(0x02025044, "System Bus")))
    table.insert(parts, string.format("mon=%d", memory.read_u32_le(0x02025978, "System Bus")))

    return table.concat(parts, "|") .. "\n"
end

local function apply_action(action_id)
    local button = ACTION_MAP[action_id]
    local input = {}

    if button ~= nil and button ~= "WAIT" then
        input[button] = true
    end

    for _ = 1, FRAME_SKIP do
        joypad.set(input, 1)
        emu.frameadvance()
    end

    joypad.set({}, 1)
end

local function handle_command(command)
    if command == "RESET" then
        savestate.load(SAVE_STATE_PATH)
        emu.frameadvance()
        return build_state_string()
    end

    local action_id = tonumber(command)
    if action_id == nil then
        action_id = 8
    end

    apply_action(action_id)
    return build_state_string()
end

local server = assert(socket.bind(HOST, PORT))
server:settimeout(0)

local client = nil
while client == nil do
    client = server:accept()
    if client == nil then
        emu.frameadvance()
    end
end

client:settimeout(0)
client:send("READY\n")

while true do
    local line, err, partial = client:receive("*l")
    local command = line or partial

    if command ~= nil and command ~= "" then
        local response = handle_command(command)
        client:send(response)
    elseif err == "closed" then
        break
    end

    emu.frameadvance()
end

client:close()
server:close()
