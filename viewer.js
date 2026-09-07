(function () {
  var ID = new URLSearchParams(location.search).get("id");
  var COND = [
    { key: "phenol1",  tag: "PH1", label: "fenol ×1",  color: "#ffd27f" },
    { key: "phenol3",  tag: "PH3", label: "fenol ×3",  color: "#ff9d3c" },
    { key: "phenol5",  tag: "PH5", label: "fenol ×5",  color: "#e2571e" },
    { key: "ethanol1", tag: "ET1", label: "etanol ×1", color: "#9ad0ff" },
    { key: "ethanol3", tag: "ET3", label: "etanol ×3", color: "#4a90e2" },
    { key: "ethanol5", tag: "ET5", label: "etanol ×5", color: "#1f5fb0" }
  ];

  if (!ID) { document.getElementById("title").textContent = "falta ?id="; return; }

  // build per-condition checkboxes
  var condBox = document.getElementById("conds");
  COND.forEach(function (c) {
    var row = document.createElement("div");
    row.className = "layer";
    row.innerHTML =
      '<span class="dot" style="background:' + c.color + '"></span>' +
      '<input type="checkbox" id="cb-' + c.tag + '" checked>' +
      '<label for="cb-' + c.tag + '">' + c.label + '</label>' +
      '<span class="d" id="d-' + c.tag + '">—</span>';
    condBox.appendChild(row);
  });

  var stage = new NGL.Stage("viewport", { backgroundColor: "#14141f" });
  if (stage.tooltip) {
    stage.tooltip.style.display = "none";
    new MutationObserver(function () { stage.tooltip.style.display = "none"; })
      .observe(stage.tooltip, { attributes: true, attributeFilter: ["style"] });
  }
  window.addEventListener("resize", function () { stage.handleResize(); });

  var tt = document.getElementById("tt");
  var mx = 0, my = 0;
  document.getElementById("viewport").addEventListener("mousemove", function (e) { mx = e.clientX; my = e.clientY; });

  Promise.all([
    fetch("manifest.json").then(function (r) { return r.json(); }),
    stage.loadFile("data/" + ID + "/crystal.pdb", { ext: "pdb", defaultRepresentation: false }),
    stage.loadFile("data/" + ID + "/probes.pdb", { ext: "pdb", defaultRepresentation: false }),
    fetch("data/" + ID + "/probes.pdb").then(function (r) { return r.text(); })
  ]).then(function (res) {
    var manifest = res[0], crystal = res[1], probes = res[2], probeTxt = res[3];
    var meta = manifest.filter(function (m) { return m.id === ID; })[0] || { conditions: {} };

    document.getElementById("title").textContent =
      ID + (meta.ligands && meta.ligands.length ? "  ·  " + meta.ligands.join(", ") : "");

    // ---- crystal representations ----
    var repCartoon = crystal.addRepresentation("cartoon", { sele: "polymer", color: "#5c7fd4", opacity: 0.9 });
    var ligSele = "hetero and not (water or ion)";
    var repLig = crystal.addRepresentation("ball+stick", { sele: ligSele, color: "element", multipleBond: "symmetric", aspectRatio: 1.6 });
    var repSurf = crystal.addRepresentation("surface", {
      sele: "polymer", color: "#5c7fd4", opacity: 0.12, side: "front", visible: false
    });

    // ---- parse probe distances per (tag,resno) ----
    var distByKey = {};   // "PH1:3" -> dist
    probeTxt.split("\n").forEach(function (l) {
      if (l.indexOf("HETATM") !== 0 || l.length < 66) return;
      var tag = l.substring(17, 20).trim();
      var resno = parseInt(l.substring(22, 26).trim(), 10);
      var bf = parseFloat(l.substring(60, 66).trim());
      distByKey[tag + ":" + resno] = bf;
    });

    // ---- probe representations ----
    var reps = {}, halos = {};
    COND.forEach(function (c) {
      reps[c.tag] = probes.addRepresentation("ball+stick", {
        sele: "[" + c.tag + "]", color: c.color, radiusScale: 0.35, aspectRatio: 1.4
      });
      halos[c.tag] = probes.addRepresentation("spacefill", {
        sele: "[" + c.tag + "]", color: c.color, opacity: 0.16, radiusScale: 0.9
      });
      var d = meta.conditions[c.key] && meta.conditions[c.key].min_dist;
      document.getElementById("d-" + c.tag).textContent = (d == null ? "—" : d.toFixed(1));
    });

    stage.autoView();

    // ---- distance table ----
    var tbl = document.getElementById("tbl");
    COND.forEach(function (c) {
      var m = meta.conditions[c.key] || {};
      var tr = document.createElement("tr");
      var d = m.min_dist;
      var cc = d == null ? "#888" : d < 2.5 ? "#5fd39b" : d < 5 ? "#f2df8b" : "#f08a97";
      tr.innerHTML = "<td>" + c.label + "</td>" +
        "<td style='color:#777'>" + (m.n_mol || 0) + " mol</td>" +
        "<td style='color:" + cc + "'>" + (d == null ? "—" : d.toFixed(2)) + "</td>";
      tbl.appendChild(tr);
    });

    // ---- hover tooltip ----
    stage.signals.hovered.add(function (pp) {
      if (!pp || !pp.atom || pp.component !== probes) { tt.style.display = "none"; return; }
      var ap = pp.atom;
      var d = distByKey[ap.resname + ":" + ap.resno];
      var cd = COND.filter(function (x) { return x.tag === ap.resname; })[0];
      tt.textContent = (cd ? cd.label : ap.resname) + "  ·  molécula " + ap.resno +
        (d == null ? "" : "  ·  " + d.toFixed(2) + " Å al ligando");
      tt.style.left = (mx + 14) + "px"; tt.style.top = (my - 10) + "px"; tt.style.display = "block";
    });

    // ---- controls ----
    function bindRep(id, rep) {
      document.getElementById(id).addEventListener("change", function (e) { rep.setVisibility(e.target.checked); });
    }
    bindRep("cb-prot", repCartoon);
    bindRep("cb-lig", repLig);
    bindRep("cb-surf", repSurf);

    var haloOn = true;
    document.getElementById("cb-halo").addEventListener("change", function (e) {
      haloOn = e.target.checked; applyFilter();
    });
    COND.forEach(function (c) {
      document.getElementById("cb-" + c.tag).addEventListener("change", applyFilter);
    });

    var slDist = document.getElementById("sl-dist"), slRad = document.getElementById("sl-rad");
    slDist.addEventListener("input", applyFilter);
    slRad.addEventListener("input", function () {
      var v = parseFloat(slRad.value);
      document.getElementById("v-rad").textContent = v.toFixed(2);
      COND.forEach(function (c) { reps[c.tag].setParameters({ radiusScale: v }); });
    });

    function applyFilter() {
      var maxD = parseFloat(slDist.value);
      document.getElementById("v-dist").textContent = maxD >= 20 ? "todo" : maxD.toFixed(1) + " Å";
      COND.forEach(function (c) {
        var on = document.getElementById("cb-" + c.tag).checked;
        // molecules of this tag within maxD
        var keep = [];
        Object.keys(distByKey).forEach(function (k) {
          var p = k.split(":");
          if (p[0] === c.tag && distByKey[k] <= maxD) keep.push(p[1]);
        });
        var sele = keep.length ? "[" + c.tag + "] and (" + keep.join(" or ") + ")" : "[" + c.tag + "] and 99999";
        reps[c.tag].setSelection(sele);
        reps[c.tag].setVisibility(on);
        halos[c.tag].setSelection(sele);
        halos[c.tag].setVisibility(on && haloOn);
      });
    }
    applyFilter();

  }).catch(function (err) {
    document.getElementById("title").textContent = "Error: " + err.message;
    console.error(err);
  });
})();
