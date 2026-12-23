const $ = selector => document.querySelector(selector)
const all = selector => [...document.querySelectorAll(selector)]
const paths = {
  menu: "M3 6h18M3 12h18M3 18h18",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6",
  moon: "M21 13A9 9 0 0 1 11 3a9 9 0 1 0 10 10Z",
  sun: "M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0ZM12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5",
  zap: "M14 2 4 14h7l-1 8L20 10h-7Z",
  install: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  box: "m12 2 9 5v10l-9 5-9-5V7Zm0 20V12l9-5m-9 5L3 7m4.5-2.5 9 5",
  terminal: "m4 5 7 7-7 7m9 0h7",
  branch: "M5 18V4m0 12c0-8 14 0 14-8M7 19a2 2 0 1 1-4 0 2 2 0 0 1 4 0ZM21 5a2 2 0 1 1-4 0 2 2 0 0 1 4 0Z",
  layers: "m2 7 10-5 10 5-10 5Zm0 5 10 5 10-5M2 17l10 5 10-5",
  check: "M12 2 4 5v6c0 5 3 8 8 11 5-3 8-6 8-11V5ZM8 12l3 3 5-6",
  bars: "M4 20V10m7 10V4m7 16v-7",
  arrow: "M4 12h16m-7-7 7 7-7 7",
  right: "m9 6 6 6-6 6",
  sliders: "M3 6h4m4 0h10M3 18h10m4 0h4M11 6a2 2 0 1 1-4 0 2 2 0 0 1 4 0Zm6 12a2 2 0 1 1-4 0 2 2 0 0 1 4 0Z",
  reset: "M3 4v6h6M3 10a9 9 0 1 1 2 8",
  copy: "M9 9h12v12H9ZM15 6V3H3v12h3",
  info: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0ZM12 11v5m0-9v.3",
  done: "m4 12 5 5 11-11"
}
function icon(name) {
  return `<svg viewBox="0 0 24 24" aria-hidden="true" class="icon icon-${name}"><path d="${paths[name]}"/></svg>`
}
all("[data-icon]").forEach(node => node.outerHTML = icon(node.dataset.icon))

function theme(dark) {
  document.documentElement.classList.toggle("dark", dark)
  $("#theme").innerHTML = icon(dark ? "sun" : "moon")
  $("#theme").setAttribute("aria-label", `Switch to ${dark ? "light" : "dark"} theme`)
}
try { theme(localStorage.getItem("micro-theme") === "dark") } catch {}
$("#theme").onclick = () => {
  const dark = !document.documentElement.classList.contains("dark")
  theme(dark)
  try { localStorage.setItem("micro-theme", dark ? "dark" : "light") } catch {}
}

// The sidebar defines page order, section membership and breadcrumbs.
const pages = all("#sidebar a:not([data-crosslink])").map(link => {
  const article = $(link.hash)
  const nav = link.parentElement
  const group = [...nav.querySelectorAll("h2")].filter(h => h.compareDocumentPosition(link) & Node.DOCUMENT_POSITION_FOLLOWING).pop()
  return {article, link, nav, group, title: article.querySelector("h1").textContent}
})
function menu(open) {
  $("#menu").setAttribute("aria-expanded", open)
  $("#menu").setAttribute("aria-label", open ? "Close navigation" : "Open navigation")
  $("#sidebar").classList.toggle("open", open)
}
$("#menu").onclick = () => menu(!$("#sidebar").classList.contains("open"))
document.addEventListener("click", event => {
  if (!event.target.closest("#menu, #sidebar") || event.target.closest("a")) menu(false)
})
function route() {
  const current = pages.find(page => page.link.hash === location.hash) || pages[0]
  const {article, link, nav, group, title} = current
  for (const page of pages) {
    page.article.hidden = page !== current
    page.link.removeAttribute("aria-current")
  }
  link.setAttribute("aria-current", "page")
  all("#sidebar nav").forEach(el => el.hidden = el !== nav)
  const section = nav.getAttribute("aria-label")
  const tab = all("header nav a").find(a => a.textContent === section)
  all("header nav a").forEach(a => a.setAttribute("aria-current", a === tab))
  $(".crumb a").textContent = section
  $(".crumb a").href = tab.hash
  $(".crumb span").textContent = group.textContent
  document.title = `${title} · Micro ${section}`
  const peers = pages.filter(page => page.nav === nav)
  for (const [el, diff] of [[$("#previousPage"), -1], [$("#nextPage"), 1]]) {
    const peer = peers[peers.indexOf(current) + diff]
    el.hidden = !peer
    if (peer) {
      el.href = peer.link.hash
      el.innerHTML = diff < 0 ? `${icon("arrow")} ${peer.title}` : `${peer.title} ${icon("arrow")}`
    }
  }
  menu(false)
  if (location.hash) $("main").focus({preventScroll:true})
  window.scrollTo(0, 0)
}
window.addEventListener("hashchange", route)
route()

const dialog = $("dialog")
const query = $("#query")
const matches = $("#matches")
function search() {
  matches.replaceChildren()
  const terms = query.value.toLowerCase().trim().split(/\s+/)
  for (const page of pages) {
    const text = `${page.title} ${page.article.textContent} ${page.nav.getAttribute("aria-label")}`.toLowerCase()
    if (!terms.every(word => text.includes(word))) continue
    const result = page.link.cloneNode(true)
    result.removeAttribute("aria-current")
    result.onclick = () => dialog.close()
    matches.append(result)
  }
  if (!matches.children.length) matches.textContent = "No matching pages. Try “weights” or “prefix”."
}
$("#search").onclick = () => {
  query.value = ""
  search()
  dialog.showModal()
  query.focus()
}
$("#close").onclick = () => dialog.close()
query.oninput = search
query.onkeydown = event => {
  if (event.key === "Enter") matches.querySelector("a")?.click()
  if (event.key === "ArrowDown") matches.querySelector("a")?.focus()
}
document.addEventListener("keydown", event => {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
    event.preventDefault()
    $("#search").click()
  }
  if (event.key === "Escape") menu(false)
})
if (navigator.platform.includes("Mac")) $("#search kbd").textContent = "⌘ K"

for (const pre of all("pre")) {
  if (!pre.closest(".terminal")) {
    const shell = document.createElement("div")
    shell.className = "terminal"
    shell.innerHTML = `<div class="toolbar">${icon("terminal")}Bash <button aria-label="Copy commands">${icon("copy")}Copy</button></div>`
    pre.replaceWith(shell)
    shell.append(pre)
  }
  const button = pre.parentElement.querySelector("button")
  let timer
  button.onclick = async () => {
    try {
      await navigator.clipboard.writeText(pre.innerText)
      button.innerHTML = `${icon("done")}Copied`
    } catch {
      window.getSelection().selectAllChildren(pre)
      button.textContent = "Select & copy"
    }
    clearTimeout(timer)
    timer = setTimeout(() => button.innerHTML = `${icon("copy")}Copy`, 1800)
  }
}

const form = $("#builder")
const {size, quant, spec, warm} = form.elements
function configure() {
  const large = size.value === "8B"
  if (large !== (quant.options.length > 1)) {
    quant.replaceChildren(...(large ? ["Q5_0", "Q4_K_M"] : ["Q8_0"]).map(q => new Option(q)))
    quant.disabled = spec.disabled = !large
    spec.value = large ? "auto" : "0"
  }
  const draft = spec.value !== "0"
  const weights = [`./weights.sh ${size.value} ${quant.value}`]
  if (draft) weights.push("./weights.sh 0.6B")
  const env = [`SIZE=${size.value}`]
  if (large) env.push(`QUANT=${quant.value}`)
  if (draft) env.push(`SPEC=${spec.value}`)
  const args = warm.checked ? "--warm" : '"Explain binary search." 128'
  $("#builder pre").innerHTML = `${weights.join("\n")}\n<span>${env.join(" ")}</span> ./ask ${args}`
  $("#hint").textContent = draft
    ? "The 0.6B draft proposes tokens. The 8B model checks each guess before you see it."
    : `Greedy decoding uses only the ${size.value} model.${large ? "" : " Drafting is available with the 8B target."}`
  $("#prompt").textContent = warm.checked
    ? "At the You> prompt, type “Explain binary search.” Press Enter to stream the answer. Press Ctrl D to exit."
    : "The last command asks about binary search, generates up to 128 tokens and exits."
}
form.onchange = configure
$("#resetConfig").onclick = () => {
  form.reset()
  configure()
}
configure()

const checkpoint = $("#checkpoint")
checkpoint.onchange = () => {
  const [model, format] = checkpoint.value.split(" ")
  const gb = [0.63, 1.83, 4.27, 5.71, 5.02][checkpoint.selectedIndex]
  $("#file").textContent = `Qwen3-${model}-${format}.gguf · ${gb} GB`
  $("#weights pre").textContent = `./weights.sh ${checkpoint.value}`
}
checkpoint.onchange()

const steps = [
  ["The sky is green today", "The draft proposes four tokens after “The”."],
  ["The sky is green today", "The target agrees on “sky is” but predicts “blue” next. Discard “green” and everything after it."],
  ["The sky is blue", "Commit the two matching guesses and the target’s correction. Three tokens advanced in one pass."]
]
function showStep(i) {
  const [tokens, description] = steps[i]
  $("#tokens").innerHTML = tokens.split(" ").map((t, n) =>
    `<span class="${!n ? "" : !i ? "draft" : i === 1 && n > 2 ? "reject" : "accept"}">${t}</span>`).join(" ")
  $("#explain").textContent = description
  $("#step").textContent = `${i + 1} / ${steps.length}`
  $("#back").disabled = i === 0
  $("#back").onclick = () => showStep(i - 1)
  $("#next").textContent = i === steps.length - 1 ? "Restart" : "Next step"
  $("#next").onclick = () => showStep((i + 1) % steps.length)
}
showStep(0)

const reused = $("#reuseCount")
reused.oninput = () => {
  $("#count").textContent = Number(reused.value).toLocaleString("en-US")
  $("#savings").textContent = `${(reused.max - reused.value).toLocaleString("en-US")} positions to compute · ${(100 * reused.value / reused.max).toFixed(1)}% skipped`
}
$("#measured").onclick = () => {
  reused.value = reused.defaultValue
  reused.oninput()
}
reused.oninput()

// Recorded visible tokens/s; each chart compares one workload and device.
function chart(target, rows, note) {
  const max = Math.max(...rows.map(row => row[1]))
  $(target).innerHTML = rows.map(([label, rate]) =>
    `<div class="metric"><span>${label}</span><strong>${rate.toFixed(2)} tok/s</strong>
      <div><div style="width:${rate / max * 100}%"></div></div></div>`).join("") + `<p>${note}</p>`
}
function microChart() {
  if ($('[name="mode"]:checked').value === "fresh") {
    chart("#chart", [["CUDA llama.cpp", 24.50], ["Early Micro", 50.48], ["Micro + DFlash", 104.72]],
      "4.28× the throughput of CUDA llama.cpp on fresh requests, based on unrounded rates.")
  } else {
    chart("#chart", [["Early Micro", 54.41], ["Micro + DFlash", 110.70]],
      "6,041 matching prompt positions reused. Stock llama.cpp was measured only on fresh requests.")
  }
}
all('[name="mode"]').forEach(input => input.onchange = microChart)
microChart()
$("#suite").onchange = () => {
  if ($("#suite").selectedIndex === 0) {
    chart("#l4chart", [["Greedy", 16.21], ["DFlash", 66.69]],
      "13 of 164 answers changed. Greedy passed 127 tasks and DFlash passed 126.")
  } else {
    chart("#l4chart", [["Greedy", 16.41], ["DFlash", 32.00]],
      "10 of 12 answers changed. Every response reached the 128-token cap.")
  }
}
$("#suite").onchange()
