-- section_filter.lua
--
-- Walks the document. When it sees an H2 (level-2 Header) whose text
-- starts with a known emoji, it:
--   1. removes the emoji from the header text
--   2. opens a raw-LaTeX environment matching the emoji's section class
--   3. collects all subsequent blocks until the next H2 (or end of doc)
--      and places them inside that environment
--   4. closes the environment
--
-- This produces clean LaTeX like \begin{warmupbox}...\end{warmupbox}
-- which pdf_design.tex styles.

-- Map from leading emoji glyph(s) to environment name.
local emoji_to_env = {
  ["🔁"] = "warmupbox",
  ["✨"] = "ahabox",
  ["🧒"] = "explainbox",
  ["📚"] = "deepbox",
  ["🔑"] = "keybox",
  ["💻"] = "codebox",
  -- 🧠 and 🎤 disambiguated below by text content
  ["❓"] = "selfcheckbox",
  ["🃏"] = "flashbox",
  ["📖"] = "litbox",
  ["🔗"] = "linksbox",
  ["🎯"] = "goalbox",
  ["⏱"]  = "timebox",
  ["📋"] = "prereqbox",
  ["🛠"]  = "planbox",
  ["📝"] = "journalbox",
  ["🎓"] = "phdbox",
  ["🔥"] = "weakbox",
  ["🎨"] = "mindmapbox",
}

-- Reconstruct the plain-text content of a Header for emoji detection.
local function header_text(header)
  local buf = {}
  for _, inl in ipairs(header.content) do
    if inl.t == "Str" then
      table.insert(buf, inl.text)
    elseif inl.t == "Space" or inl.t == "SoftBreak" then
      table.insert(buf, " ")
    elseif inl.text then
      table.insert(buf, inl.text)
    end
  end
  return table.concat(buf)
end

-- Walk the Inlines of a header, strip a leading emoji string, return
-- the cleaned Inlines and the matched emoji (or nil if no match).
local function strip_leading_emoji(inlines)
  if #inlines == 0 then return inlines, nil end
  local first = inlines[1]
  if first.t ~= "Str" then return inlines, nil end
  -- The first Str token may be the emoji alone, or emoji+text.
  for emoji, env in pairs(emoji_to_env) do
    if first.text:sub(1, #emoji) == emoji then
      local rest = first.text:sub(#emoji + 1)
      local new_inlines = {}
      if rest ~= "" then
        table.insert(new_inlines, pandoc.Str(rest))
      end
      for i = 2, #inlines do
        table.insert(new_inlines, inlines[i])
      end
      -- Trim a leading space token if present.
      while #new_inlines > 0 and (new_inlines[1].t == "Space" or
            (new_inlines[1].t == "Str" and new_inlines[1].text == "")) do
        table.remove(new_inlines, 1)
      end
      return new_inlines, emoji
    end
  end
  return inlines, nil
end

-- Disambiguate 🧠 (recall vs micro-task) and 🎤 (teach vs defense)
-- using header text.
local function refine_env(emoji, text)
  if emoji == "🧠" then
    if text:lower():find("recall") then return "recallbox" end
    return "microbox"
  elseif emoji == "🎤" then
    if text:lower():find("teach") then return "teachbox" end
    return "defensebox"
  end
  return emoji_to_env[emoji]
end

-- Add 🧠 and 🎤 to detection set without picking one env yet.
local detect_set = {}
for e, _ in pairs(emoji_to_env) do detect_set[e] = true end
detect_set["🧠"] = true
detect_set["🎤"] = true

local function detect_emoji(inlines)
  if #inlines == 0 then return nil end
  local first = inlines[1]
  if first.t ~= "Str" then return nil end
  for emoji, _ in pairs(detect_set) do
    if first.text:sub(1, #emoji) == emoji then return emoji end
  end
  return nil
end

-- Strip arbitrary leading emoji string from inlines (just the bytes).
local function strip_emoji_bytes(inlines, emoji)
  if #inlines == 0 then return inlines end
  local first = inlines[1]
  if first.t ~= "Str" then return inlines end
  local rest = first.text:sub(#emoji + 1)
  local new_inlines = {}
  if rest ~= "" then
    table.insert(new_inlines, pandoc.Str(rest))
  end
  for i = 2, #inlines do
    table.insert(new_inlines, inlines[i])
  end
  while #new_inlines > 0 and (new_inlines[1].t == "Space" or
        (new_inlines[1].t == "Str" and new_inlines[1].text == "")) do
    table.remove(new_inlines, 1)
  end
  return new_inlines
end

-- Stringify inlines for text search
local function inlines_text(inls)
  local buf = {}
  for _, inl in ipairs(inls) do
    if inl.t == "Str" then table.insert(buf, inl.text)
    elseif inl.t == "Space" then table.insert(buf, " ")
    elseif inl.t == "Strong" or inl.t == "Emph" then
      table.insert(buf, inlines_text(inl.content))
    end
  end
  return table.concat(buf)
end

-- Detect TL;DR blockquote by searching first paragraph for "TL;DR"
local function is_tldr_blockquote(b)
  if b.t ~= "BlockQuote" then return false end
  if #b.content == 0 then return false end
  local first_block = b.content[1]
  if first_block.t ~= "Para" and first_block.t ~= "Plain" then return false end
  local txt = inlines_text(first_block.content)
  return txt:find("TL;DR") ~= nil
end

-- Strip leading "TL;DR:" prefix from inlines (handles Strong wrapper)
local function strip_tldr_prefix(inls)
  if #inls == 0 then return inls end
  local first = inls[1]
  -- Pattern 1: Strong{Str "TL;DR:"} or Strong{Str "TL;DR"} + ":"
  if first.t == "Strong" then
    local txt = inlines_text(first.content)
    if txt:find("^TL;DR") then
      -- Drop the Strong, drop following Space/Str ":" if needed
      local new_inls = {}
      for i = 2, #inls do table.insert(new_inls, inls[i]) end
      while #new_inls > 0 and new_inls[1].t == "Space" do
        table.remove(new_inls, 1)
      end
      return new_inls
    end
  end
  -- Pattern 2: plain Str starting with "TL;DR:"
  if first.t == "Str" and first.text:find("^TL;DR") then
    local rest = first.text:gsub("^TL;DR%s*:?%s*", "")
    local new_inls = {}
    if rest ~= "" then table.insert(new_inls, pandoc.Str(rest)) end
    for i = 2, #inls do table.insert(new_inls, inls[i]) end
    return new_inls
  end
  return inls
end

-- Render TL;DR blockquote as standalone tldrbox
local function render_tldr(bq)
  local out = {}
  table.insert(out, pandoc.RawBlock("latex", "\\begin{tldrbox}"))
  for i, blk in ipairs(bq.content) do
    if i == 1 and (blk.t == "Para" or blk.t == "Plain") then
      local stripped = strip_tldr_prefix(blk.content)
      table.insert(out, pandoc.Para(stripped))
    else
      table.insert(out, blk)
    end
  end
  table.insert(out, pandoc.RawBlock("latex", "\\end{tldrbox}"))
  return out
end

-- Main: rewrite the block list.
function Pandoc(doc)
  local blocks = doc.blocks
  local out = {}
  local i = 1
  while i <= #blocks do
    local b = blocks[i]

    -- Special case: standalone TL;DR blockquote (always rendered outside boxes)
    if is_tldr_blockquote(b) then
      for _, blk in ipairs(render_tldr(b)) do
        table.insert(out, blk)
      end
      i = i + 1
    elseif b.t == "Header" and b.level == 2 then
      local emoji = detect_emoji(b.content)
      if emoji then
        local text = header_text(b)
        local env = refine_env(emoji, text)

        -- Collect blocks until next H2 (or end). TL;DR blockquotes inside
        -- this range are pulled OUT (rendered after closing this section).
        local body = {}
        local pending_tldrs = {}
        i = i + 1
        while i <= #blocks and not (blocks[i].t == "Header" and blocks[i].level == 2) do
          if is_tldr_blockquote(blocks[i]) then
            table.insert(pending_tldrs, blocks[i])
          else
            table.insert(body, blocks[i])
          end
          i = i + 1
        end

        table.insert(out, pandoc.RawBlock("latex", "\\begin{" .. env .. "}"))
        for _, blk in ipairs(body) do
          table.insert(out, blk)
        end
        table.insert(out, pandoc.RawBlock("latex", "\\end{" .. env .. "}"))

        -- Emit any TL;DRs after closing the section
        for _, tldr in ipairs(pending_tldrs) do
          for _, blk in ipairs(render_tldr(tldr)) do
            table.insert(out, blk)
          end
        end
      else
        table.insert(out, b)
        i = i + 1
      end
    else
      table.insert(out, b)
      i = i + 1
    end
  end
  doc.blocks = out
  return doc
end
