-- Run from repository root with lua tests/render_scale.lua. No game required.
local callbacks, files, rate = {}, {}, 0.9
re = { on_frame = function(cb) table.insert(callbacks, cb) end }
fs = {
    read = function(path) return files[path] end,
    write = function(path, value) files[path] = value end,
}
sdk = {
    find_type_definition = function() return true end,
    get_native_singleton = function() return true end,
    call_native_func = function(_, _, method, value)
        if method == "get_ImageQualityRate" then return rate end
        assert(method == "set_ImageQualityRate")
        rate = value
    end,
}
dofile("reframework/RE3DLSS.lua")
for _, scale in ipairs({1, 0.667, 0.58, 0.5, 0, 0.667, 0}) do
    files["RE3DLSS_mode.txt"] = string.format("%.4f", scale)
    for _ = 1, 30 do
        for _, cb in ipairs(callbacks) do cb() end
    end
    assert(rate == (scale == 0 and 0.9 or scale))
    assert(files["RE3DLSS_status.txt"]:sub(1, 6) == string.format("%.4f", rate))
end
print("All render presets and slider restoration passed")
