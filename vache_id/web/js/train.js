import { lineChart } from "./charts.js";
import {
  ACTIVE, api, busy, button, date, empty, field, h, hero, percent, progress, refresh, segmented, slider, store,
  tip, toast, watchJob, put, waiting } from "./core.js";

const SCOPES = [
  { value: "head", label: "Head uniquement", hint: "Le plus rapide. Le réseau pré-entraîné reste figé ; seule la projection finale (la « head ») apprend." },
  { value: "last", label: "Derniers blocs", hint: "Recommandé. Adapte les couches les plus profondes aux motifs de robe tout en gardant les features générales." },
  { value: "full", label: "Réseau complet", hint: "Le plus lent. Il faut beaucoup de photos par vache pour éviter qu'il ne les apprenne par cœur (overfitting)." },
];
const RATES = [0.00001, 0.00003, 0.0001, 0.0003, 0.001];
const STATUS = { queued: "Démarrage", running: "Entraînement", completed: "Terminé", failed: "Échec", cancelled: "Annulé" };
const metricsHelp = () => [
  h("b", {}, "Rank-1"), " : part des photos held-out dont la vraie vache arrive en tête du classement.", h("br"), h("br"),
  h("b", {}, "mAP"), " (mean Average Precision) : récompense aussi le fait de classer toutes les photos de la bonne vache avant celles des autres vaches. Plus exigeant que Rank-1.", h("br"), h("br"),
  h("b", {}, "Open-set accuracy"), " : part des décisions correctes au threshold calibré, en comptant à la fois les vaches connues bien nommées et les vaches inconnues bien rejetées. C'est le chiffre le plus proche de l'usage réel.",
];
// The split is asked of the server (it groups each clip's frames), once the sliders have been still this long.
const PLAN_DELAY = 250;

export default function trainView(root) {
  const settings = {
    base_model_id: null, name: "", scope: "last", epochs: 6, learning_rate: 0.0001,
    cows_per_batch: 6, photos_per_cow: 4, margin: 0.3, holdout: 0.25, unknown_cows: 0.2, seed: 0, patience: 3,
  };
  let nameEdited = false;
  // The pending split request (see renderSummary), and the latest one asked, so an older answer is ignored.
  let planTimer;
  let planned = 0;
  const loadModels = h("div", { role: "status" }, waiting("Chargement des modèles…"));
  const loadJobs = h("div", { role: "status" }, waiting("Chargement des entraînements…"));
  const form = h("section", { class: "card form" }, loadModels);
  const live = h("section", { class: "card live-run" }, loadJobs);
  const summary = h("p", { class: "summary" });
  const startButton = button("Lancer l'entraînement", start);
  // Photos confirmed since the default model was made (by the operator, or by two readings of an ear tag): once
  // there are enough, retraining is one button away. It is never started without asking.
  const suggestion = h("section", { class: "card suggestion", hidden: true });
  root.append(
    hero("Entraînement", "Faites le fine-tuning d'un modèle sur votre troupeau et regardez-le apprendre. Une partie des photos de chaque vache est mise de côté (held-out) pour mesurer le vrai progrès."),
    suggestion,
    h("div", { class: "grid train" }, form, live),
  );

  function renderSuggestion() {
    const next = store.status?.retraining;
    suggestion.hidden = !next || ACTIVE.includes(store.job?.status);
    if (suggestion.hidden) return;
    const retrain = button("Réentraîner maintenant", () => busy(retrain, async () => {
      const base = store.models.find((model) => model.id === next.model_id);
      const stamp = new Date().toLocaleString("fr-FR", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
      const job = await api("/training", { method: "POST", body: {
        ...settings, base_model_id: next.model_id, name: `${(base?.name ?? "Modèle").replace(/ · .*$/, "")} · troupeau ${stamp}` } });
      watchJob(job);
    }, "Démarrage…"));
    put(suggestion,
      h("div", { class: "suggestion-body" },
        h("h2", {}, next.ready ? "Réentraînement conseillé" : "Prochain réentraînement"),
        h("p", { class: "caption" }, `${next.new_photos} ${next.new_photos === 1 ? "photo confirmée" : "photos confirmées"} depuis « ${next.model} » (${date(next.since)}). `,
          next.ready
            ? "Le modèle par défaut peut apprendre d'elles : les vaches seront mieux reconnues, surtout d'un jour à l'autre."
            : `Conseillé à partir de ${next.needed} : confirmez les vaches proposées dans Identifier ou dans « À identifier ».`)),
      next.ready ? retrain : progress(next.new_photos / next.needed, `${next.new_photos} sur ${next.needed}`, false));
  }

  function defaultName() {
    const base = store.models.find((model) => model.id === settings.base_model_id);
    const stamp = new Date().toLocaleString("fr-FR", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
    return base ? `${base.name.replace(/ · .*$/, "")} · troupeau ${stamp}` : "";
  }

  function renderForm() {
    if (!store.models.length) {
      put(form, empty("Aucun modèle de départ", "Ajoutez d'abord un modèle pré-entraîné.",
        h("a", { class: "button primary", href: "#/models" }, "Ajouter un modèle")));
      return;
    }
    if (!store.models.some((model) => model.id === settings.base_model_id)) {
      settings.base_model_id = store.status?.default_model ?? store.models.at(-1).id;
    }
    if (!nameEdited) settings.name = defaultName();
    const base = h("select", {
      onChange: () => { settings.base_model_id = base.value; if (!nameEdited) name.value = settings.name = defaultName(); renderSummary(); },
    }, store.models.map((model) => h("option", { value: model.id, selected: model.id === settings.base_model_id }, model.name)));
    const name = h("input", { value: settings.name, maxLength: 80, onInput: () => { nameEdited = true; settings.name = name.value; } });
    const scopeHint = h("span", { class: "hint" }, SCOPES.find((scope) => scope.value === settings.scope).hint);
    const set = (key) => (value) => { settings[key] = value; renderSummary(); };
    put(form, 
      h("h2", {}, "Paramètres"),
      field("Partir de", base, null, "Le modèle existant à affiner. Il n'est pas modifié : l'entraînement crée un nouveau modèle, que vous pourrez comparer à l'ancien."),
      field("Nom du nouveau modèle", name),
      h("div", { class: "field" }, h("span", { class: "field-label" }, "Partie entraînée",
        tip("Quelle partie du réseau a le droit de changer. Plus on en libère, plus le modèle s'adapte à votre troupeau, mais plus il faut de photos et de temps, et plus le risque d'overfitting (apprendre les photos par cœur au lieu de reconnaître les vaches) augmente.")),
        segmented(SCOPES, settings.scope, (value) => {
          settings.scope = value;
          scopeHint.textContent = SCOPES.find((scope) => scope.value === value).hint;
        }), scopeHint),
      slider({ label: "Epochs", min: 1, max: 30, step: 1, value: settings.epochs, onInput: set("epochs"),
        help: [h("b", {}, "Une epoch"), " = un passage complet sur toutes les photos d'entraînement. Plus d'epochs = plus d'apprentissage, mais au-delà d'un certain point le modèle apprend les photos par cœur (overfitting).",
          h("br"), h("br"), "La meilleure epoch sur les photos held-out est conservée automatiquement, et l'entraînement s'arrête de lui-même quand il ne progresse plus (voir Patience dans Avancé) : en mettre un peu trop coûte peu. Conseil : 6 à 10."] }),
      h("div", { class: "field" }, h("span", { class: "field-label" }, "Learning rate",
        tip("La taille des corrections appliquées aux poids du réseau à chaque step. Trop grand : l'entraînement devient instable ou « oublie » ce que le modèle pré-entraîné savait. Trop petit : presque rien ne bouge. 1e-4 se lit 0,0001.")),
        segmented(RATES.map((rate) => ({ value: rate, label: rate.toExponential(0) })), settings.learning_rate,
          (value) => { settings.learning_rate = value; }),
        h("span", { class: "hint" }, "Plus bas = plus prudent. Essayez 1e-4 pour les derniers blocs, 1e-3 pour head uniquement.")),
      h("div", { class: "grid two tight" },
        slider({ label: "Vaches par batch", min: 2, max: 16, step: 1, value: settings.cows_per_batch, onInput: set("cows_per_batch"),
          help: "Un batch est le petit groupe de photos traité à chaque step. La loss compare les vaches d'un même batch entre elles : plus de vaches = des comparaisons plus difficiles et plus instructives, mais plus de mémoire et de temps par step." }),
        slider({ label: "Photos par vache", min: 2, max: 8, step: 1, value: settings.photos_per_cow, onInput: set("photos_per_cow"),
          help: "Nombre de photos de chaque vache dans un batch. Il en faut au moins 2 pour apprendre à rapprocher les photos d'une même vache. Taille du batch = vaches × photos." })),
      slider({ label: "Photos held-out par vache", min: 0, max: 0.5, step: 0.05, value: settings.holdout,
        format: (value) => percent(value), onInput: set("holdout"),
        help: "Part des photos de chaque vache mises de côté et jamais utilisées pour l'entraînement. Elles servent à mesurer honnêtement les progrès (Rank-1, mAP) et à calibrer le threshold. Au moins 2 photos par vache restent toujours pour l'entraînement." }),
      slider({ label: "Vaches gardées comme inconnues", min: 0, max: 0.5, step: 0.05, value: settings.unknown_cows,
        format: (value) => percent(value), onInput: set("unknown_cows"),
        help: "Part des vaches entièrement exclues de l'entraînement. Elles jouent le rôle de vaches étrangères au troupeau : le threshold est choisi pour qu'au plus 5 % d'entre elles soient acceptées à tort, et l'open-set accuracy mesure ce rejet." }),
      h("span", { class: "hint block" }, "Ces vaches ne servent jamais à l'entraînement. Elles représentent les vaches hors du troupeau, pour que le threshold apprenne à les rejeter."),
      h("details", {},
        h("summary", {}, "Avancé"),
        slider({ label: "Triplet margin", min: 0.05, max: 1, step: 0.05, value: settings.margin,
          format: (value) => value.toFixed(2), onInput: set("margin"),
          help: "La loss (batch-hard triplet) exige que, pour chaque photo, la photo la moins ressemblante de la même vache soit plus proche que la photo la plus ressemblante d'une autre vache, d'au moins cette marge. Plus grande = séparation plus stricte, mais entraînement plus difficile." }),
        h("span", { class: "hint" }, "De combien les photos d'une même vache doivent être plus proches que celles de l'autre vache la plus ressemblante."),
        slider({ label: "Patience (early stopping)", min: 0, max: 10, step: 1, value: settings.patience,
          format: (value) => (value ? `${value} epoch${value > 1 ? "s" : ""}` : "jamais"), onInput: set("patience"),
          help: "Arrête l'entraînement après ce nombre d'epochs sans progrès sur les photos held-out : les epochs suivantes n'auraient fait que coûter du temps, la meilleure étant de toute façon conservée. 0 = toujours aller jusqu'au bout." }),
        field("Random seed", h("input", { type: "number", min: 0, value: settings.seed,
          onInput: (event) => { settings.seed = Math.max(0, Number(event.target.value) || 0); renderSummary(); } }), null,
          "Fixe le hasard : répartition held-out, choix des vaches inconnues, composition des batches. Même seed + mêmes données = même résultat. Changez-la pour vérifier qu'un bon résultat n'est pas dû à la chance.")),
      summary,
      startButton,
    );
    renderSummary();
  }

  function renderSummary() {
    clearTimeout(planTimer);
    if (!settings.base_model_id) return;
    startButton.disabled = true;
    planTimer = setTimeout(async () => {
      const asked = ++planned;
      try {
        // The name does not change the split: a cleared name field must not make the request invalid.
        const numbers = await api("/training/plan", { method: "POST", body: { ...settings, name: settings.name || "plan" } });
        if (asked === planned) showPlan(numbers);
      } catch (error) {
        if (asked === planned) put(summary, error.message);
      }
    }, PLAN_DELAY);
  }

  function showPlan(numbers) {
    const ready = numbers.cows >= 2;
    put(summary, ready
      ? [`${numbers.cows} vaches pour l'entraînement · ${numbers.unknown_cows} gardées comme inconnues · ${numbers.validation} photos held-out · ${numbers.steps} steps`,
        tip("Un step = un batch traité puis une correction des poids. Nombre de steps = steps par epoch × epochs ; chaque epoch voit à peu près toutes les photos d'entraînement une fois.",
          h("br"), h("br"), "Les images d'une même vidéo restent du même côté : une vache n'a de photos held-out que si elle a été filmée ou photographiée à au moins deux moments différents."),
        numbers.validation ? null : [h("br"), "Aucune photo held-out : filmez au moins une vache une deuxième fois (un autre jour, ou une autre vidéo). Sans elles, l'entraînement ne peut ni mesurer ses progrès, ni calibrer le threshold."]]
      : "L'entraînement demande au moins deux vaches avec deux photos chacune. Ajoutez des photos dans Troupeau.");
    summary.classList.toggle("warning", !ready || !numbers.validation);
    startButton.disabled = !ready || ACTIVE.includes(store.job?.status);
  }

  async function start() {
    await busy(startButton, async () => {
      const job = await api("/training", { method: "POST", body: settings });
      nameEdited = false;
      watchJob(job);
    }, "Démarrage…");
    renderSummary();
  }

  function renderLive() {
    const job = store.job;
    if (!job) {
      put(live, h("h2", {}, "Suivi en direct"),
        h("p", { class: "muted" }, "Lancez un entraînement pour voir la loss et l'accuracy held-out évoluer à chaque step."));
      return;
    }
    const running = ACTIVE.includes(job.status);
    const elapsed = ((job.finished_at ?? Date.now() / 1000) - (job.started_at ?? job.created_at));
    const eta = running && job.step ? (elapsed / job.step) * (job.steps - job.step) : null;
    const smoothed = [];
    job.losses.reduce((average, loss, index) => {
      const next = index ? average * 0.8 + loss * 0.2 : loss;
      smoothed.push({ x: index + 1, y: next });
      return next;
    }, 0);
    const curves = (key) => [
      ...(job.baseline?.[key] != null ? [{ x: 0, y: job.baseline[key] }] : []),
      ...job.epochs.filter((entry) => entry[key] != null).map((entry) => ({ x: entry.epoch, y: entry[key] })),
    ];
    const quality = (entry) => [entry?.open_set_accuracy ?? entry?.mAP ?? -1, entry?.mAP ?? -1];
    const better = (a, b) => quality(a)[0] > quality(b)[0] || (quality(a)[0] === quality(b)[0] && quality(a)[1] > quality(b)[1]);
    const best = job.epochs.reduce((top, entry) => (!top || better(entry, top) ? entry : top), null);
    const openSet = job.baseline?.open_set_accuracy != null;
    const regressed = !running && best && job.baseline && quality(best)[0] < quality(job.baseline)[0];
    const cells = (entry) => [
      h("td", {}, percent(entry.rank1)), h("td", {}, percent(entry.mAP)),
      openSet ? [h("td", {}, percent(entry.identification_rate)), h("td", {}, percent(1 - entry.false_accept_rate))] : null,
      h("td", {}, entry.threshold?.toFixed(3) ?? "—"),
    ];
    put(live,
      h("div", { class: "row between" },
        h("h2", {}, job.settings.name),
        h("span", { class: `pill ${job.status}` }, running ? h("i") : null, STATUS[job.status])),
      h("p", { class: "muted" }, job.phase,
        job.split ? ` · ${job.split.cows} vaches, ${job.split.train} photos d'entraînement et ${job.split.validation} held-out${job.split.unknown_cows ? `, ${job.split.unknown_cows} vaches inconnues (${job.split.unknown} photos)` : ""}` : ""),
      progress(job.steps ? job.step / job.steps : 0,
        `Step ${job.step} sur ${job.steps || "…"} · ${Math.round(elapsed)} s écoulées${eta != null ? ` · environ ${Math.ceil(eta)} s restantes` : ""}`, running),
      job.error ? h("p", { class: "notice error" }, job.error) : null,
      job.stopped_early ? h("p", { class: "caption" }, `Early stopping après l'epoch ${job.epochs.length} sur ${job.settings.epochs} : plus de progrès sur les photos held-out depuis ${job.settings.patience} epoch${job.settings.patience > 1 ? "s" : ""}. La meilleure epoch est conservée.`) : null,
      regressed ? h("p", { class: "notice error" }, "Le fine-tuning n'a pas battu le modèle de départ sur les photos held-out. Gardez le modèle de départ, ou essayez Head uniquement, un learning rate plus bas ou moins d'epochs.") : null,
      h("h3", {}, "Training loss", tip("La loss mesure l'erreur du modèle sur le batch courant : de combien la photo la moins ressemblante d'une vache reste plus loin que la photo la plus ressemblante d'une autre vache, plus la triplet margin. 0 = toutes les contraintes respectées.",
        h("br"), h("br"), "En gris la valeur brute à chaque step (bruitée, car chaque batch est différent), en bleu une moyenne lissée. Regardez la tendance, pas les pics.")),
      h("p", { class: "caption" }, "Distance entre la photo la plus difficile d'une même vache et l'autre vache la plus confondable. Elle doit globalement baisser."),
      lineChart({
        height: 170,
        series: [
          { values: job.losses.map((loss, index) => ({ x: index + 1, y: loss })), color: "var(--gray)", width: 1, opacity: 0.6 },
          { values: smoothed, color: "var(--blue)", width: 2.5 },
        ],
        xLabel: (x) => `step ${Math.round(x)}`, yFormat: (y) => y.toFixed(2),
      }),
      job.split?.validation
        ? [
          h("h3", {}, "Held-out accuracy", tip(...metricsHelp())),
          h("p", { class: "caption" }, h("b", { class: "blue-text" }, "Rank-1"), " et ", h("b", { class: "green-text" }, "mAP"),
            " sur des photos que le modèle ne voit jamais à l'entraînement",
            openSet ? [". L'", h("b", {}, "open-set accuracy"), " compte aussi les vaches inconnues rejetées au threshold calibré"] : null,
            ". L'epoch 0 est le modèle de départ. Si les courbes montent puis redescendent, c'est de l'overfitting."),
          lineChart({
            height: 170, yDomain: [0, 1],
            series: [
              { values: curves("rank1"), color: "var(--blue)", dots: true, label: "Rank-1" },
              { values: curves("mAP"), color: "var(--green)", dots: true, label: "mAP" },
              { values: curves("open_set_accuracy"), color: "var(--text)", dots: true, label: "Open-set accuracy" },
            ],
            xLabel: (x) => `epoch ${Math.round(x)}`, yFormat: (y) => percent(y),
          }),
        ]
        : job.split ? h("p", { class: "notice" }, "Aucune photo n'a été mise de côté (held-out) : impossible de mesurer l'accuracy pendant ce run.") : null,
      job.epochs.length ? h("div", { class: "table-wrap" }, h("table", { class: "table" },
        h("thead", {}, h("tr", {}, [
          ["Epoch", "Une epoch = un passage complet sur les photos d'entraînement. La ligne en bleu gras est la meilleure epoch, celle qui a été enregistrée."],
          ["Loss", "Moyenne de la training loss sur l'epoch. Plus bas = contraintes mieux respectées sur les photos d'entraînement."],
          ["Rank-1", "Part des photos held-out dont la vraie vache arrive en tête."],
          ["mAP", "mean Average Precision : qualité du classement complet des photos de la bonne vache."],
          ...(openSet ? [
            ["Connues nommées", "Part des photos held-out de vaches connues qui sont à la fois en tête du classement et au-dessus du threshold."],
            ["Inconnues rejetées", "Part des photos de vaches inconnues dont le score reste sous le threshold (1 − taux de fausses acceptations)."],
          ] : []),
          ["Threshold", "Threshold calibré à cette epoch : le plus bas qui laisse passer au plus 5 % des vaches inconnues."],
        ].map(([label, help]) => h("th", {}, label, tip(help))))),
        h("tbody", {},
          job.baseline ? h("tr", { class: "muted" }, h("td", {}, "Départ"), h("td", {}, "—"), cells(job.baseline)) : null,
          job.epochs.map((entry) => h("tr", { class: entry === best && !running ? "best" : "" },
            h("td", {}, entry.epoch), h("td", {}, entry.loss.toFixed(4)), cells(entry)))))) : null,
      h("div", { class: "row" },
        running ? button("Annuler", (event) => busy(event.currentTarget, () => api(`/training/${job.id}/cancel`, { method: "POST" })), "secondary") : null,
        job.model_id ? h("a", { class: "button primary", href: `#/identify/${job.model_id}` }, "Tester le nouveau modèle") : null,
        job.model_id ? h("a", { class: "button secondary", href: "#/models" }, "Voir dans Modèles") : null),
    );
  }

  // What is already loaded shows at once; the server's answer redraws only what differs.
  let seen = { models: null, cows: null, job: store.job, status: store.status };
  const drawForm = () => {
    if (store.models === seen.models && store.cows === seen.cows) return;
    seen = { ...seen, models: store.models, cows: store.cows };
    renderForm();
  };
  if (store.models.length) {
    drawForm();
    renderSuggestion();
  }
  const unsubscribe = store.subscribe(() => {
    if (seen.models || store.models.length) drawForm();
    if (store.job !== seen.job || store.status !== seen.status) {
      seen = { ...seen, job: store.job, status: store.status };
      renderLive();
      renderSummary();
      renderSuggestion();
    }
  });
  Promise.all([refresh("models", "cows", "status"), api("/training")])
    .then(([, jobs]) => { drawForm(); renderSuggestion(); if (jobs[0] && jobs[0].id !== store.job?.id) watchJob(jobs[0]); else { renderLive(); } })
    .catch((error) => toast(error.message, "error"))
    .finally(() => { loadModels.remove(); loadJobs.remove(); });
  return unsubscribe;
}
