-- Make inline code breakable in LaTeX output (adds \allowbreak after separators).
local esc = {
  ["\\"]="\\textbackslash{}", ["{"]="\\{", ["}"]="\\}", ["$"]="\\$", ["&"]="\\&",
  ["#"]="\\#", ["_"]="\\_", ["%"]="\\%", ["~"]="\\textasciitilde{}", ["^"]="\\textasciicircum{}",
}
local brk = { ["/"]=true, ["_"]=true, ["."]=true, [","]=true, ["-"]=true, ["="]=true, [":"]=true, ["("]=true, [")"]=true, ["|"]=true, [" "]=true }
function Code(el)
  if not FORMAT:match("latex") then return nil end
  local out = {}
  for ch in el.text:gmatch(utf8.charpattern) do
    if ch == " " then
      out[#out+1] = "\\ \\allowbreak{}"
    else
      out[#out+1] = esc[ch] or ch
      if brk[ch] then out[#out+1] = "\\allowbreak{}" end
    end
  end
  return pandoc.RawInline("latex", "{\\small\\texttt{" .. table.concat(out) .. "}}")
end
