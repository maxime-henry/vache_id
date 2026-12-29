import { histogram } from "./charts.js";
import { howItWorks } from "./how.js";
import {
  api, busy, button, date, empty, h, hero, ndjson, percent, progress, refresh, store, tip, toast, put, waiting } from "./core.js";

const HELP = {
  rank1: "Part des photos dont la vraie vache arrive en tête du classement des scores.",
  rank5: "Part des photos dont la vraie vache est parmi les 5 premières. Utile pour savoir si le modèle « hésite » entre quelques vaches.",
  mAP: "mean Average Precision : récompense le fait de classer toutes les photos de la bonne vache avant celles des autres. Plus exigeant que Rank-1 ; 100 % = classement parfait.",
  openSet: "Part des décisions correctes au threshold calibré, en comptant les vaches connues bien nommées et les vaches inconnues bien rejetées. Le chiffre le plus proche de l'usage réel.",
  bestEpoch: "L'epoch dont les poids ont été conservés : celle qui a obtenu le meilleur résultat sur les photos held-out.",
  heldOut: "Held-out = mesuré sur des photos mises de côté, que le modèle n'a jamais vues à l'entraînement. Le petit chiffre coloré est l'écart en points par rapport au modèle de départ.",
  ci: "95% CI (confidence interval) : avec si peu de photos, le vrai Rank-1 se situe probablement (à 95 %) dans cette fourchette. Plus il y a de photos, plus elle se resserre.",
};

const interval = (range) => (range ? `${percent(range[0])}–${percent(range[1])}` : null);

export default function modelsView(root) {
  const initial = h("div", { class: "card loading-card", role: "status" }, waiting("Chargement des modèles…"));
  const list = h("div", { class: "model-list" }, initial);
  const catalog = h("div", { class: "grid three" });
  const reports = new Map();
  const guide = h("details", { class: "card model-guide", onToggle: () => {
    if (guide.open && !guide.querySelector(".how")) guide.append(howItWorks());
  } }, h("summary", {}, "Comment ça marche"));
  root.append(
    hero("Modèles", "Partez d'un réseau pré-entraîné, puis faites-en le fine-tuning sur votre troupeau. Chaque modèle garde son propre threshold et son propre index de photos."),
    list,
    h("h2", { class: "section-title" }, "Ajouter un modèle pré-entraîné",
      tip("Pré-entraîné = déjà entraîné sur des millions d'images génériques. Il sait extraire des features visuelles utiles (formes, textures, motifs) sans rien connaître de vos vaches. Le fine-tuning l'adapte ensuite à votre troupeau.")),
    h("p", { class: "section-lead" }, "Les poids sont téléchargés une seule fois depuis Internet, puis tout tourne sur cet ordinateur."),
    catalog,
    guide,
  );

  function renderCatalog(backbones) {
    put(catalog, ...Object.entries(backbones).map(([id, backbone]) => {
      const add = button("Ajouter", () => busy(add, async () => {
        const model = await api("/models", { method: "POST", body: { backbone: id } });
        await refresh("models", "status");
        toast(`${model.name} est prêt.`);
      }, "Téléchargement…"), id === "dinov2" ? "primary" : "secondary");
      return h("article", { class: "card backbone" },
        id === "dinov2" ? h("span", { class: "badge blue" }, "Recommandé") : null,
        h("h3", {}, backbone.label), h("p", { class: "muted" }, backbone.summary),
        h("div", { class: "row between" }, h("span", { class: "caption" }, `${backbone.download_mb} Mo à télécharger`), add));
    }));
  }

  function metricsLine(model) {
    const { epochs, baseline, best_epoch: bestEpoch, evaluation } = model.metrics;
    const lines = [];
    const best = epochs?.find((entry) => entry.epoch === bestEpoch);
    if (best?.rank1 != null) {
      lines.push(h("div", { class: "stat-row" },
        stat("Rank-1 held-out", percent(best.rank1), baseline && delta(best.rank1, baseline.rank1), `${HELP.rank1} ${HELP.heldOut}`),
        stat("mAP held-out", percent(best.mAP), baseline && delta(best.mAP, baseline.mAP), `${HELP.mAP} ${HELP.heldOut}`),
        best.open_set_accuracy != null
          ? stat("Open-set accuracy", percent(best.open_set_accuracy), baseline && delta(best.open_set_accuracy, baseline.open_set_accuracy), `${HELP.openSet} ${HELP.heldOut}`)
          : null,
        stat("Meilleure epoch", `${bestEpoch} sur ${epochs.length}`, null, HELP.bestEpoch)));
    }
    if (evaluation) {
      if (evaluation.by_day) lines.push(dayLines(evaluation.by_day));
      const range = interval(evaluation.rank1_ci);
      lines.push(h("p", { class: "caption" },
        `Dernière évaluation sur le troupeau : Rank-1 ${percent(evaluation.rank1)}${range ? ` (95% CI ${range})` : ""} · mAP ${percent(evaluation.mAP)} sur ${evaluation.queries} photos.`));
    }
    return lines;
  }

  // Accuracy against photos of the same cow from another day (what matters at the next milking) and from the same one.
  function dayLines(byDay) {
    const line = (label, item) => h("p", { class: "caption" }, h("b", {}, label), item
      ? ` : Rank-1 ${percent(item.rank1)}${item.rank1_ci ? ` (95% CI ${interval(item.rank1_ci)})` : ""} · ${item.queries} ${item.queries === 1 ? "photo" : "photos"} de ${item.query_cows} ${item.query_cows === 1 ? "vache" : "vaches"}`
      : " : aucune photo à comparer.");
    return h("div", { class: "day-lines" }, line("Autre jour", byDay.other_day), line("Même jour, ou jour incertain", byDay.same_day));
  }

  function stat(label, value, extra, help) {
    return h("div", { class: "stat" }, h("span", { class: "stat-value" }, value, extra), h("span", { class: "stat-label" }, label, help && tip(help)));
  }

  function delta(after, before) {
    const change = Math.round((after - before) * 100);
    return h("span", { class: `delta ${change > 0 ? "up" : change < 0 ? "down" : ""}` }, `${change > 0 ? "+" : ""}${change}`);
  }

  function chips(settings) {
    if (!settings.epochs) return null;
    const scope = { head: "Head uniquement", last: "Derniers blocs", full: "Réseau complet" }[settings.scope];
    return h("div", { class: "chips" }, [
      scope, `${settings.epochs} epochs`, `Learning rate ${settings.learning_rate}`,
      `Batch ${settings.cows_per_batch}×${settings.photos_per_cow}`, `Triplet margin ${settings.margin}`,
      `${Math.round(settings.holdout * 100)} % held-out`,
    ].map((text) => h("span", { class: "chip" }, text)));
  }

  // How the threshold was set: by the automatic calibration on photos of other days, by hand, or not yet.
  function calibration(model) {
    const done = model.metrics.calibration;
    if (!done) return null;
    const when = date(done.at);
       const aside = (done.set_aside ? ` ${done.set_aside} ${done.set_aside === 1 ? "photo qui ne ressemblait pas à sa vache a été mise" : "photos qui ne ressemblaient pas à leur vache ont été mises"} de côté.` : "")
         + (done.redundant ? ` ${done.redundant} ${done.redundant === 1 ? "image qui répétait une meilleure vue de la même vidéo est ignorée" : "images qui répétaient une meilleure vue de la même vidéo sont ignorées"}.` : "");
    if (done.source === "manual") {
      return h("p", { class: "caption calibration" }, `Threshold réglé à la main le ${when}.${done.suggested != null ? ` Le calibrage automatique proposerait ${done.suggested.toFixed(3)}.` : ""}${aside} `,
        button("Revenir au calibrage automatique", () => update(model, { auto_threshold: true }), "plain small"));
    }
    if (done.suggested != null) {
      return h("p", { class: "caption calibration" }, `Calibré automatiquement le ${when} sur ${done.queries} photos de ${done.cows} vaches, chacune comparée aux photos de sa vache prises un autre jour.${aside}`);
    }
    return h("p", { class: "caption calibration" }, `Pas encore calibré sur ce troupeau (${when}) : il faut des photos d'autres jours, ${done.queries} comparaisons et ${done.cows} vaches pour l'instant, sur ${done.needed?.queries ?? 20} et ${done.needed?.cows ?? 3}. Confirmez des vaches dans Identifier ou dans « À identifier ».${aside}`);
  }

  function renderList() {
    if (!store.models.length) {
      put(list, empty("Aucun modèle", "Ajoutez DINOv2 ci-dessous. Il distingue bien les motifs de robe sans aucun entraînement."));
      return;
    }
    const names = new Map(store.models.map((model) => [model.id, model.name]));
    put(list, ...[...store.models].reverse().map((model) => {
      const panel = h("div", { class: "evaluation" });
      const evaluate = button("Évaluer sur le troupeau", () => runEvaluation(model, panel, evaluate), "secondary small",
        { title: "Compare chaque photo du troupeau à toutes les autres pour mesurer le modèle et choisir un threshold." });
      const actions = h("div", { class: "row" },
        evaluate,
        h("a", { class: "button secondary small", href: `#/identify/${model.id}` }, "Tester"),
        model.default ? null : button("Définir par défaut", () => update(model, { default: true }), "secondary small"),
        button("Renommer", () => {
          const name = prompt("Nom du modèle", model.name);
          if (name && name !== model.name) update(model, { name });
        }, "plain small"),
        button("Supprimer", () => {
          if (confirm(`Supprimer ${model.name} ? Son fichier et son index de photos seront effacés.`)) remove(model);
        }, "plain small danger"));
      const card = h("article", { class: "card model" },
        h("div", { class: "row between wrap" },
          h("div", {},
            h("div", { class: "row" }, h("h3", {}, model.name),
              model.default ? h("span", { class: "badge blue" }, "Par défaut") : null,
              h("span", { class: "badge" }, model.parent_id ? "Fine-tuné" : "Pré-entraîné")),
            h("p", { class: "caption" }, [
              model.backbone_label, `${model.embed_dim} features`, date(model.created_at),
              model.parent_id ? `issu de ${names.get(model.parent_id) ?? "un modèle supprimé"}` : null,
              model.threshold != null ? `threshold ${model.threshold.toFixed(3)}` : "pas encore de threshold",
            ].filter(Boolean).join(" · "))),
          actions),
        metricsLine(model),
        calibration(model),
        chips(model.settings),
        panel);
      if (reports.has(model.id)) showReport(model, panel, reports.get(model.id));
      return card;
    }));
  }

  async function update(model, body) {
    try {
      await api(`/models/${model.id}`, { method: "PATCH", body });
      await refresh("models", "status");
    } catch (error) {
      toast(error.message, "error");
    }
  }

  async function remove(model) {
    try {
      await api(`/models/${model.id}`, { method: "DELETE" });
      reports.delete(model.id);
      await refresh("models", "status");
      toast(`${model.name} a été supprimé.`);
    } catch (error) {
      toast(error.message, "error");
    }
  }

  async function runEvaluation(model, panel, trigger) {
    trigger.disabled = true;
    put(panel, progress(0, "Préparation…"));
    try {
      for await (const event of ndjson(`/models/${model.id}/evaluate`)) {
        if (event.type === "locating") {
          put(panel, progress(event.done / Math.max(event.total, 1), `Détection des vaches sur les photos du troupeau · ${event.done} sur ${event.total}`));
        } else if (event.type === "indexing") {
          put(panel, progress(event.done / Math.max(event.total, 1), `Calcul des embeddings du troupeau · ${event.done} sur ${event.total}`));
        } else if (event.type === "report") {
          reports.set(model.id, event);
          showReport(model, panel, event);
        }
      }
    } catch (error) {
      put(panel, h("p", { class: "notice error" }, error.message));
    } finally {
      trigger.disabled = false;
    }
  }

  function showReport(model, panel, report) {
    let threshold = model.threshold ?? report.threshold;
    const chart = histogram({ genuine: report.genuine, impostor: report.impostor });
    const readout = h("p", { class: "readout" });
    const use = button("", () => update(model, { threshold }), "primary small");
    const value = h("output");
    const range = h("input", {
      type: "range", min: -0.2, max: 1, step: 0.005, value: threshold,
      onInput: () => { threshold = Number(range.value); sync(); },
    });
    function sync() {
      const known = report.genuine.filter((value, index) => report.correct[index] && value >= threshold).length;
      const unknown = report.impostor.filter((value) => value >= threshold).length;
      chart.setThreshold(threshold);
      value.textContent = threshold.toFixed(3);
      put(readout, 
        h("span", {}, h("b", { class: "blue-text" }, percent(known / report.queries)), " des photos du troupeau sont correctement nommées"),
        h("span", {}, h("b", { class: "orange-text" }, percent(unknown / report.queries)), " des vaches inconnues seraient acceptées à tort"));
      use.textContent = `Utiliser ${threshold.toFixed(3)} comme threshold`;
      use.hidden = model.threshold != null && Math.abs(model.threshold - threshold) < 0.0005;
    }
    put(panel, 
      report.by_day ? dayLines(report.by_day) : null,
      h("p", { class: "caption" }, report.basis === "other_day"
        ? "Les chiffres et le threshold suggéré ci-dessous comparent chaque photo aux photos de sa vache prises un autre jour."
        : `Pas encore assez de photos d'autres jours (${report.by_day?.other_day?.queries ?? 0} sur ${report.needed?.queries ?? 20}, de ${report.by_day?.other_day?.query_cows ?? 0} vaches sur ${report.needed?.cows ?? 3}) : les chiffres ci-dessous mêlent des photos du même jour et sont optimistes.`),
      h("div", { class: "stat-row" },
        stat("Rank-1", percent(report.rank1), null, HELP.rank1), stat("Rank-5", percent(report.rank5), null, HELP.rank5),
        stat("mAP", percent(report.mAP), null, HELP.mAP),
        stat("Photos vérifiées", report.queries, null, "Nombre de photos utilisées comme requêtes. Seules les vaches qui ont au moins deux photos peuvent être vérifiées."),
        report.rank1_ci ? stat("95% CI du Rank-1", interval(report.rank1_ci), null, HELP.ci) : null),
      h("p", { class: "caption" }, "Chaque photo du troupeau est comparée aux autres. ",
        h("b", { class: "blue-text" }, "Bleu"), " : son score pour sa propre vache. ",
        h("b", { class: "orange-text" }, "Orange"), " : son meilleur score pour une autre vache — ce qu'obtiendrait une vache absente du troupeau.",
        tip("Lecture de l'histogramme : l'axe horizontal est le score de similarité, la hauteur la part des photos à ce score.", h("br"), h("br"),
          "Un bon modèle sépare nettement les deux bosses : le bleu à droite, l'orange à gauche. Le trait noir est le threshold : tout ce qui est à sa droite est accepté. ",
          "Là où les couleurs se chevauchent, des erreurs sont inévitables : déplacer le threshold échange des vaches connues rejetées contre des inconnues acceptées.")),
      chart,
      h("label", { class: "field" }, h("span", { class: "field-label" }, "Threshold",
        tip("Score minimum pour accepter la vache la plus proche. Déplacez-le pour voir, en direct, la part des photos bien nommées (bleu) et la part des vaches inconnues acceptées à tort (orange). Rien n'est modifié tant que vous ne cliquez pas « Utiliser … comme threshold »."), value), range),
      readout,
      h("div", { class: "row" }, use,
        button(`Suggéré : ${report.threshold.toFixed(3)}`, () => { threshold = report.threshold; range.value = threshold; sync(); }, "plain small"),
        tip("Le threshold suggéré est le plus bas qui, vu le nombre de scores orange, laisse passer au plus 5 % des vaches inconnues avec 90 % de certitude. ",
          "Sur peu de photos, la part mesurée est très incertaine : il est donc plus strict que « 5 % des scores orange » (sous 45 scores orange, il les rejette tous).")),
      report.clip_photos
        ? h("p", { class: "caption" }, `${report.clip_photos} photos viennent de vidéos : elles ne sont jamais comparées aux autres images de la même vidéo, presque identiques, qui gonfleraient les scores.`)
        : h("p", { class: "notice" }, "Si des photos d'une même vache ont été prises à quelques secondes d'intervalle, elles se ressemblent trop : ces chiffres sont alors optimistes. Pour une mesure honnête, testez des photos d'un autre jour dans Identifier ou lancez le benchmark (voir le README)."),
      report.training_photos
        ? h("p", { class: "caption" }, `Les ${report.training_photos} photos qui ont servi à entraîner ce modèle ne sont pas utilisées comme requêtes : il les connaît par cœur.`)
        : model.parent_id ? h("p", { class: "notice" }, "Ce modèle a été entraîné avant que Vache ID ne retienne ses photos d'entraînement : ces chiffres sont optimistes. Les chiffres held-out ci-dessus sont l'estimation honnête.") : null,
      report.queries < 30 ? h("p", { class: "notice" }, `Seulement ${report.queries} photos ont pu être vérifiées. Ajoutez plus de photos par vache pour des chiffres fiables.`) : null,
    );
    sync();
  }

  // The models already loaded show at once; the server's answer redraws them only when it differs.
  let shown = null;
  const draw = () => {
    if (store.models === shown) return;
    shown = store.models;
    renderList();
  };
  if (store.models.length) draw();
  const unsubscribe = store.subscribe(() => { if (shown || store.models.length) draw(); });
  api("/backbones").then(renderCatalog).catch((error) => toast(error.message, "error"));
  refresh("models", "status").then(draw).catch((error) => toast(error.message, "error")).finally(() => initial.remove());
  return unsubscribe;
}
