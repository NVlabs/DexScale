# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale dashboard --web`` — web dashboard."""

from __future__ import annotations

import importlib.util
import ipaddress
import json
import logging
import os
import re
import subprocess
import sys
import time as _time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlsplit

import requests as _req
from flask import Flask, Response, jsonify, render_template_string, request
from werkzeug.exceptions import ServiceUnavailable

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError

_HTML = r"""
<!DOCTYPE html>
<html><head>
<title>DexScale</title>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{
  --bg:#f3f5f4;--card:#fff;--border:#dce0dd;--text:#1a1a1a;--dim:#7a8a7d;
  --nv:#76b900;--nv2:#5a8f00;--nvl:#e8f5d0;
  --blue:#0066cc;--red:#cc3030;--yellow:#d49000;--purple:#7040b0;--cyan:#008080;--orange:#c06020;
}
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Inter',-apple-system,system-ui,sans-serif;background:var(--bg);color:var(--text);font-size:14px}

/* Header */
.hdr{background:#1a1a1a;color:#fff;padding:16px 32px;display:flex;align-items:center;justify-content:space-between}
.hdr h1{font-size:24px;font-weight:800}.hdr .dex{color:var(--nv)}.hdr .tag{font-size:11px;color:#888;margin-left:12px}
.hdr-r{display:flex;gap:16px;align-items:center;font-size:13px;color:#aaa}
.hdr-r .v{color:#fff;font-weight:700}.hdr-r .g{color:var(--nv)}.hdr-r .b{color:#6af}.hdr-r .r{color:#f66}
.ts{font-size:11px;color:#666}

/* Nav tabs */
.nav{background:#222;padding:0 32px;display:flex;gap:0;border-bottom:1px solid #333}
.nav-tab{padding:12px 20px;color:#888;font-size:13px;font-weight:600;cursor:pointer;border-bottom:2px solid transparent;
  transition:all .15s;user-select:none}
.nav-tab:hover{color:#ccc;background:#2a2a2a}
.nav-tab.active{color:var(--nv);border-bottom-color:var(--nv)}
.nav-tab .badge{font-size:10px;background:#333;color:#aaa;padding:1px 6px;border-radius:10px;margin-left:6px}
.nav-tab.active .badge{background:var(--nv2);color:#fff}
.tab-content{display:none}.tab-content.active{display:block}

/* Placeholder sections */
.placeholder{padding:60px 40px;text-align:center}
.ph-icon{font-size:56px;margin-bottom:16px;opacity:.7}
.ph-title{font-size:22px;font-weight:700;color:var(--text);margin-bottom:8px}
.ph-sub{font-size:14px;color:var(--dim);max-width:500px;margin:0 auto;line-height:1.6}
.ph-features{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:14px;max-width:900px;
  margin:30px auto 0;text-align:left}
.ph-feat{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:16px;
  box-shadow:0 1px 3px rgba(0,0,0,.04)}
.ph-feat-icon{font-size:24px;margin-bottom:8px}
.ph-feat-title{font-size:14px;font-weight:700;color:var(--text);margin-bottom:4px}
.ph-feat-desc{font-size:12px;color:var(--dim);line-height:1.5}
.ph-badge{display:inline-block;padding:3px 10px;border-radius:12px;font-size:10px;font-weight:700;
  text-transform:uppercase;background:#f0e8ff;color:var(--purple);margin-bottom:16px}

/* Agg bar */
.agg{display:flex;gap:10px;padding:20px 32px 0}
.agg-c{flex:1;background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px 16px;text-align:center;
  box-shadow:0 1px 3px rgba(0,0,0,.04)}
.agg-v{font-size:28px;font-weight:800;line-height:1.1}
.agg-l{font-size:10px;color:var(--dim);text-transform:uppercase;letter-spacing:.8px;margin-top:4px}
.agg-v.fps{color:var(--cyan)}.agg-v.jobs{color:var(--nv)}.agg-v.gpu{color:var(--purple)}.agg-v.env{color:var(--orange)}

/* Sections */
.sec{padding:20px 32px 0}
.sec-t{font-size:12px;color:var(--nv2);text-transform:uppercase;letter-spacing:1.5px;font-weight:700;margin-bottom:12px}

/* Home: pulse strip */
.pulse{display:flex;gap:24px;padding:20px 32px 0;flex-wrap:wrap}
.pulse-c{flex:1;min-width:220px;background:var(--card);border:1px solid var(--border);border-radius:10px;padding:16px 18px;
  box-shadow:0 1px 3px rgba(0,0,0,.04)}
.pulse-l{font-size:10px;color:var(--dim);text-transform:uppercase;letter-spacing:.8px;font-weight:700;margin-bottom:6px}
.pulse-v{font-size:14px;font-weight:600;color:var(--text);line-height:1.4}
.pulse-v .big{font-size:22px;font-weight:800;display:inline-block}
.pulse-v .g{color:var(--nv)}.pulse-v .b{color:var(--blue)}.pulse-v .r{color:var(--red)}
.pulse-v .y{color:var(--yellow)}.pulse-v .dim{color:var(--dim)}

/* Home: active job compact cards (linked to Jobs tab) */
.home-jobs{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:12px}
.hj{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px 16px;
  box-shadow:0 1px 3px rgba(0,0,0,.04)}
.hj-hdr{display:flex;justify-content:space-between;align-items:start;gap:8px;margin-bottom:10px}
.hj-name{font-size:13px;font-weight:700;color:var(--text);word-break:break-word}
.hj-tag{font-size:10px;color:var(--dim);margin-top:2px}
.hj-eta{font-size:10px;font-weight:700;color:var(--nv);background:var(--nvl);
  padding:2px 6px;border-radius:6px;white-space:nowrap;flex-shrink:0}
.hj-metrics{display:flex;gap:14px;font-size:11px;color:var(--dim);margin-bottom:8px}
.hj-metrics b{color:var(--text);font-weight:700;font-size:13px;display:block}
.hj-bar{height:4px;background:var(--bg);border-radius:2px;overflow:hidden;margin-top:4px}
.hj-bar-fg{height:100%;background:var(--nv);border-radius:2px;transition:width .3s}

/* Home: activity feed */
.feed{background:var(--card);border:1px solid var(--border);border-radius:10px;overflow:hidden}
.feed-row{display:flex;align-items:center;gap:12px;padding:10px 16px;border-bottom:1px solid var(--border);font-size:13px}
.feed-row:last-child{border-bottom:none}
.feed-icon{font-size:13px;width:18px;flex-shrink:0;text-align:center}
.feed-icon.ok{color:var(--nv)}.feed-icon.bad{color:var(--red)}.feed-icon.warn{color:var(--yellow)}
.feed-time{font-size:11px;color:var(--dim);width:80px;flex-shrink:0;font-variant-numeric:tabular-nums}
.feed-msg{flex:1;color:var(--text)}
.feed-meta{font-size:11px;color:var(--dim);flex-shrink:0}

/* Home: quick actions */
.qact{display:flex;gap:10px;flex-wrap:wrap}
.qbtn{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px 18px;cursor:pointer;
  font-size:13px;font-weight:600;color:var(--text);transition:all .15s;display:inline-flex;align-items:center;gap:8px;
  box-shadow:0 1px 3px rgba(0,0,0,.04)}
.qbtn:hover{border-color:var(--nv);color:var(--nv2);background:#fafdf4}
.qbtn .icon{font-size:16px}

/* Home: alerts */
.alerts{display:flex;flex-direction:column;gap:8px}
.alert{background:#fff8e6;border:1px solid #f0d878;border-left:3px solid var(--yellow);
  border-radius:8px;padding:10px 14px;font-size:13px;color:#7a5a10;display:flex;align-items:center;gap:10px}
.alert.crit{background:#fde8e8;border-color:#f0a0a0;border-left-color:var(--red);color:#8a2020}
.alert .icon{font-size:14px;flex-shrink:0}
.empty-state{padding:20px;text-align:center;color:var(--dim);font-size:12px}

/* Server cards */
.srv-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(480px,1fr));gap:14px}
.srv{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:20px;
  box-shadow:0 1px 3px rgba(0,0,0,.04)}
.srv-hdr{display:flex;align-items:center;gap:10px;margin-bottom:14px}
.srv-dot{width:10px;height:10px;border-radius:50%;flex-shrink:0}
.srv-dot.on{background:var(--nv);box-shadow:0 0 6px rgba(118,185,0,.4)}
.srv-dot.off{background:var(--red);opacity:.5}
.srv-dot.starting{background:var(--yellow);animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
.srv-name{font-size:16px;font-weight:700}.srv-info{font-size:12px;color:var(--dim);margin-left:auto}
.srv-actions{display:flex;gap:6px;margin-left:10px}
.sbtn{padding:3px 9px;border-radius:5px;border:1px solid var(--border);background:var(--bg);color:var(--dim);cursor:pointer;font-size:11px;font-weight:600}
.sbtn:hover{color:var(--text);border-color:var(--dim)}.sbtn.danger:hover{color:var(--red);border-color:var(--red)}
.sbtn:disabled{opacity:.5;cursor:default}

/* GPU worker cards inside server */
.gpu-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:8px}
.gpu{border:1px solid var(--border);border-radius:8px;padding:12px;cursor:pointer;transition:all .15s;
  background:var(--bg)}
.gpu:hover{border-color:var(--nv);box-shadow:0 2px 8px rgba(0,0,0,.08)}
.gpu.busy{background:var(--nvl);border-color:var(--nv)}
.gpu-id{font-size:13px;font-weight:700;color:var(--nv);margin-bottom:6px}
.gpu-task{font-size:12px;font-weight:600;color:var(--text);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.gpu-meta{font-size:11px;color:var(--dim);margin-top:4px}
.gpu.idle .gpu-task{color:var(--dim);font-weight:400}

/* Deps */
.srv-deps{margin-top:12px;display:flex;gap:4px;flex-wrap:wrap}
.dep{font-size:10px;padding:2px 6px;border-radius:3px;background:var(--bg);border:1px solid var(--border);
  font-family:monospace;color:var(--dim)}
.dep b{color:var(--nv2);font-weight:600}

/* Jobs */
.job-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(480px,1fr));gap:14px}
.job{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:20px;position:relative;
  overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,.04);transition:all .15s}
.job:hover{border-color:var(--nv);box-shadow:0 4px 12px rgba(0,0,0,.08)}
.job::before{content:'';position:absolute;top:0;left:0;right:0;height:3px;background:var(--nv)}
.job-hdr{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:14px}
.job-name{font-size:18px;font-weight:700}.job-run{font-size:11px;color:var(--dim);font-family:monospace}
.job-badge{padding:3px 10px;border-radius:16px;font-size:10px;font-weight:700;text-transform:uppercase;
  background:var(--nvl);color:var(--nv2);border:1px solid rgba(118,185,0,.2)}

.job-metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:14px}
.jm{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:10px 8px;text-align:center}
.jm-v{font-size:22px;font-weight:800;line-height:1.1}
.jm-l{font-size:10px;color:var(--dim);text-transform:uppercase;letter-spacing:.5px;margin-top:3px}
.jm-v.rew{color:var(--nv)}.jm-v.fps{color:var(--cyan)}.jm-v.it{color:var(--purple)}.jm-v.env{color:var(--orange)}

.pbar{margin-bottom:12px}
.pbar-bg{width:100%;height:6px;background:var(--border);border-radius:3px;overflow:hidden}
.pbar-fg{height:100%;background:var(--nv);border-radius:3px;transition:width .5s}
.pbar-t{display:flex;justify-content:space-between;font-size:11px;color:var(--dim);margin-top:4px}
.pbar-t .pct{color:var(--nv);font-weight:700}

.job-tags{display:flex;gap:6px;flex-wrap:wrap}
.jtag{font-size:11px;padding:3px 8px;border-radius:5px;background:var(--bg);border:1px solid var(--border);color:var(--dim)}
.jtag b{color:var(--text);font-weight:600}

.task-bars{margin-bottom:12px}
.tbar{display:flex;align-items:center;gap:8px;margin-bottom:3px;font-size:12px}
.tbar-name{min-width:120px;color:var(--text)}
.tbar-bg{flex:1;height:4px;background:var(--border);border-radius:2px;overflow:hidden}
.tbar-fg{height:100%;background:var(--cyan);border-radius:2px}
.tbar-ct{min-width:60px;text-align:right;color:var(--dim)}

.add-btn{margin-top:10px;padding:7px 14px;border-radius:6px;border:1px dashed var(--border);
  background:transparent;color:var(--nv);cursor:pointer;font-size:12px;font-weight:600;transition:all .15s}
.add-btn:hover{background:var(--nvl);border-color:var(--nv)}

/* Per-job expandable sections */
.job-expand{margin-top:12px;display:flex;gap:6px;flex-wrap:wrap}
.job-expand-btn{padding:5px 12px;border-radius:6px;border:1px solid var(--border);background:var(--bg);
  cursor:pointer;font-size:11px;font-weight:600;color:var(--dim);transition:all .15s;display:flex;align-items:center;gap:4px}
.job-expand-btn:hover{border-color:var(--nv);color:var(--nv);background:var(--nvl)}
.job-expand-btn .dot{width:6px;height:6px;border-radius:50%;background:var(--dim)}
.job-expand-btn:hover .dot{background:var(--nv)}
.job-section{margin-top:10px;padding:12px;background:var(--bg);border:1px solid var(--border);border-radius:8px;
  font-size:12px;color:var(--dim);display:none}
.job-section.open{display:block}
.job-section-title{font-size:11px;font-weight:700;color:var(--text);text-transform:uppercase;letter-spacing:.5px;margin-bottom:8px}
.job-section-placeholder{text-align:center;padding:16px;color:var(--dim);font-style:italic}

.job-actions{display:flex;gap:8px;margin-top:12px}
.pause-btn{padding:7px 16px;border-radius:8px;border:1px solid var(--border);background:var(--card);
  cursor:pointer;font-size:12px;font-weight:600;transition:all .2s;display:flex;align-items:center;gap:6px}
.pause-btn:hover{border-color:var(--yellow);background:#fff8f0;box-shadow:0 2px 8px rgba(212,144,0,.1)}
.pause-btn .icon{font-size:14px;transition:transform .2s}
.pause-btn:hover .icon{transform:scale(1.15)}
.pause-btn.paused{border-color:var(--nv);color:var(--nv)}
.pause-btn.paused:hover{background:var(--nvl);box-shadow:0 2px 8px rgba(118,185,0,.1)}

.empty{text-align:center;padding:60px;color:var(--dim)}
.empty code{color:var(--nv2);background:var(--nvl);padding:2px 6px;border-radius:4px;font-size:12px}

/* Modal */
.modal{display:none;position:fixed;top:0;left:0;right:0;bottom:0;background:rgba(0,0,0,.5);z-index:100;
  align-items:center;justify-content:center}
.modal.open{display:flex}
.modal-c{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:24px;
  min-width:440px;max-width:560px;box-shadow:0 16px 48px rgba(0,0,0,.15)}
.modal-t{font-size:17px;font-weight:700;margin-bottom:16px}
.modal-f{margin-bottom:12px}
.modal-l{font-size:11px;color:var(--dim);text-transform:uppercase;letter-spacing:.5px;margin-bottom:4px}
.modal-i{width:100%;padding:8px 10px;border-radius:6px;border:1px solid var(--border);background:var(--bg);
  color:var(--text);font-size:13px;font-family:monospace}
.modal-i:focus{outline:none;border-color:var(--nv)}
.modal-btns{display:flex;gap:8px;justify-content:flex-end;margin-top:16px}
.mbtn{padding:7px 16px;border-radius:6px;border:none;cursor:pointer;font-weight:600;font-size:12px}
.mbtn.ok{background:var(--nv);color:#000}.mbtn.no{background:var(--bg);color:var(--dim);border:1px solid var(--border)}
.modal-r{margin-top:10px;font-size:12px;padding:6px;border-radius:4px;display:none}
.modal-r.ok{display:block;background:var(--nvl);color:var(--nv2)}
.modal-r.err{display:block;background:#fde8e8;color:var(--red)}

/* Evaluation tab */
.eval-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(460px,1fr));gap:14px}
.ev{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:18px 20px;
  box-shadow:0 1px 3px rgba(0,0,0,.04);position:relative;overflow:hidden}
.ev::before{content:'';position:absolute;top:0;left:0;right:0;height:3px;background:var(--purple)}
.ev.active::before{background:var(--nv)}
.ev-hdr{display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:12px}
.ev-name{font-size:16px;font-weight:700;word-break:break-word}.ev-sub{font-size:11px;color:var(--dim);font-family:monospace}
.ev-metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:10px}
.ev-metrics .jm-v.sr{color:var(--purple)}
.spark{width:100%;height:46px;display:block;margin:4px 0 10px}
.spark path{fill:none;stroke:var(--purple);stroke-width:1.6}
.spark circle{fill:var(--purple)}
.clips{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px;margin-top:8px}
.clip{background:#000;border-radius:8px;overflow:hidden;border:1px solid var(--border)}
.clip video{width:100%;display:block;aspect-ratio:16/9;background:#000}
.clip-l{font-size:10px;color:#bbb;padding:3px 6px;font-family:monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ev-foot{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:10px}
.ev-err{background:#fde8e8;color:var(--red);border-radius:6px;padding:6px 8px;font-size:11px;font-family:monospace;margin-top:8px;word-break:break-all}
.preview-head{display:flex;gap:14px;font-size:11px;color:var(--dim);margin-bottom:8px}
.preview-head b{color:var(--text);font-size:13px;display:block}

/* Tasks */
.tasks{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--border);border-radius:10px;overflow:hidden;font-size:12px}
.tasks th{text-align:left;font-size:10px;color:var(--dim);text-transform:uppercase;letter-spacing:.6px;padding:10px 12px;border-bottom:1px solid var(--border);background:var(--bg)}
.tasks td{padding:10px 12px;border-bottom:1px solid var(--border);vertical-align:top}
.tasks tr:last-child td{border-bottom:none}
.tasks .tname{font-weight:700;font-size:13px}
.chip{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--border);border-radius:6px;padding:2px 6px;margin:2px 4px 2px 0;background:var(--bg);font-size:11px}
.chip .act{cursor:pointer;color:var(--nv2);font-weight:700}.chip .act:hover{text-decoration:underline}
.chip .act.purple{color:var(--purple)}
.chip .meta{color:var(--dim)}
.chip.err{border-color:#f0a0a0;background:#fde8e8;color:var(--red)}

/* Policy player */
.player{display:grid;grid-template-columns:420px 1fr;gap:14px;background:var(--card);border:1px solid var(--border);
  border-radius:12px;padding:16px 18px;box-shadow:0 1px 3px rgba(0,0,0,.04)}
.player-live iframe{width:100%;height:520px;border:1px solid var(--border);border-radius:8px;background:#111}
.player-live .job-section-placeholder{padding:60px 20px}
@media (max-width:1100px){.player{grid-template-columns:1fr}}

/* Worker detail grid */
.wd-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:14px}
.wd-box{background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:10px}
.wd-box .wd-label{font-size:10px;color:var(--dim);text-transform:uppercase;letter-spacing:.5px}
.wd-box .wd-val{font-size:18px;font-weight:700;margin-top:2px}
.wd-box .wd-sub{font-size:11px;color:var(--dim)}
.wd-paths{font-size:11px;font-family:monospace;margin-top:2px}
.wd-path{padding:2px 6px;background:var(--bg);border:1px solid var(--border);border-radius:3px;margin:2px 0;display:block}
</style>
</head><body>

<div class="hdr">
  <div style="display:flex;align-items:center;gap:14px">
    <div><h1><span class="dex">Dex</span>Scale</h1><span class="tag">Agentic Distributed RL Training at Scale</span></div>
  </div>
  <div class="hdr-r"><span id="stats"></span><span class="ts" id="ts"></span></div>
</div>
<div class="nav">
  <div class="nav-tab active" onclick="switchTab('home')">Home</div>
  <div class="nav-tab" onclick="switchTab('servers')">Servers <span class="badge" id="nav-srvs">0</span></div>
  <div class="nav-tab" onclick="switchTab('jobs')">Jobs <span class="badge" id="nav-jobs">0</span></div>
  <div class="nav-tab" onclick="switchTab('history');loadHistory(false)">History <span class="badge" id="nav-hist">·</span></div>
  <div class="nav-tab" onclick="switchTab('policies');loadPolicies()">Policy Library <span class="badge" id="nav-pol">·</span></div>
  <div class="nav-tab" onclick="switchTab('tasks');loadTasks(false)">Tasks <span class="badge" id="nav-tasks">·</span></div>
  <div class="nav-tab" id="nav-tab-evaluation" onclick="switchTab('evaluation');loadEvaluations(false)">Evaluation <span class="badge" id="nav-eval">·</span></div>
</div>

<!-- Tab: Home (active) — at-a-glance summary, active work, recent activity, actions -->
<div class="tab-content active" id="tab-home">
  <!-- Zone 0: Dex Agent narrative (hidden when no agent_notes.json on disk) -->
  <div class="sec" id="agent-sec" style="display:none">
    <div class="sec-t" style="display:flex;align-items:center;gap:10px">
      <span>🤖 Dex Agent</span>
      <span id="agent-recap" style="color:var(--dim);font-weight:400;text-transform:none;letter-spacing:0;flex:1;font-size:12px"></span>
      <span id="agent-ts" style="color:var(--dim);font-weight:400;text-transform:none;letter-spacing:0;font-size:11px"></span>
    </div>
    <div style="display:grid;grid-template-columns:2fr 1fr;gap:12px;margin-top:8px">
      <pre id="agent-board" style="background:#1a1a1a;color:#d8e2dc;padding:12px;border-radius:6px;font-family:'JetBrains Mono','Menlo',monospace;font-size:11px;line-height:1.45;overflow:auto;max-height:340px;margin:0"></pre>
      <div id="agent-actions" style="background:var(--card);border:1px solid var(--border);border-radius:6px;padding:8px;font-size:11px;max-height:340px;overflow:auto"></div>
    </div>
  </div>

  <!-- Zone 1: cluster pulse strip -->
  <div class="pulse" id="home-pulse"></div>

  <!-- Zone 2: active jobs compact view -->
  <div class="sec">
    <div class="sec-t">Active Jobs <span style="color:var(--dim);font-weight:400;text-transform:none;letter-spacing:0;margin-left:8px">— click for details</span></div>
    <div class="home-jobs" id="home-jobs"></div>
  </div>

  <!-- Zone 3: recent activity feed -->
  <div class="sec">
    <div class="sec-t">Recent Activity</div>
    <div class="feed" id="home-feed"><div class="empty-state">No recent activity recorded yet.</div></div>
  </div>

  <!-- Zone 4: quick actions -->
  <div class="sec">
    <div class="sec-t">Quick Actions</div>
    <div class="qact">
      <div class="qbtn" onclick="switchTab('jobs');document.querySelector('[data-launch-hint]')&&document.querySelector('[data-launch-hint]').scrollIntoView({behavior:'smooth'})">
        <span class="icon">▶</span> Launch Experiment
      </div>
      <div class="qbtn" onclick="switchTab('servers')">
        <span class="icon">🖥️</span> Inspect Servers
      </div>
      <div class="qbtn" onclick="poll()">
        <span class="icon">🔄</span> Refresh Now
      </div>
    </div>
  </div>

  <!-- Zone 5: health alerts at the bottom (hidden when empty) -->
  <div class="sec" id="home-alerts-sec" style="display:none;padding-bottom:32px">
    <div class="sec-t">Alerts</div>
    <div class="alerts" id="home-alerts"></div>
  </div>
</div>

<!-- Tab: Servers — just the dex_server cards (no job mixing) -->
<div class="tab-content" id="tab-servers">
  <div class="agg" id="agg"></div>
  <div class="sec" style="padding-bottom:32px">
    <div style="display:flex;align-items:center;gap:12px;margin-bottom:12px">
      <div class="sec-t" style="margin:0">DexScaleServers</div>
      <button class="sbtn" id="consolidate-btn" title="Prune rows of dead OSMO workflows, repair mismatched rows, register new workflows and start missing tunnels" onclick="consolidateServers(this)">⟳ consolidate</button>
      <span id="consolidate-msg" style="font-size:12px;color:var(--dim)"></span>
    </div>
    <div class="srv-grid" id="servers"></div>
  </div>
</div>

<!-- Tab: Jobs — running/recent jobs, no server cards -->
<div class="tab-content" id="tab-jobs">
  <div class="sec" style="padding-bottom:32px">
    <div class="sec-t">Running Jobs</div>
    <div class="job-grid" id="jobs"></div>
  </div>
</div>

<!-- Tab: History — completed (+ active) runs aggregated from orchestrator.json -->
<div class="tab-content" id="tab-history">
  <div class="sec" style="padding-bottom:32px">
    <div class="sec-t" style="display:flex;align-items:center;gap:10px">
      Recent Runs
      <span style="color:var(--dim);font-weight:400;text-transform:none;letter-spacing:0">— from logs/experiments/*/orchestrator.json on each server</span>
      <span id="history-cache-age" style="color:var(--dim);font-weight:400;text-transform:none;letter-spacing:0;margin-left:auto;font-size:11px"></span>
      <span onclick="loadHistory(true)" style="cursor:pointer;color:var(--blue);font-weight:600;text-transform:none;letter-spacing:0;font-size:11px;padding:4px 10px;border:1px solid var(--blue);border-radius:6px;user-select:none">↻ Refresh</span>
    </div>
    <div id="history-tbl"><div class="empty-state" style="padding:20px;color:var(--dim)">Click History tab to load.</div></div>
  </div>
</div>

<!-- Tab: Policy Library — reads $DEX_SCALE_POLICY_LIBRARY/<task>/<name>.yaml -->
<div class="tab-content" id="tab-policies">
  <div class="sec" style="padding-bottom:32px">
    <div class="sec-t" style="display:flex;align-items:center;gap:10px">
      Policies
      <span style="color:var(--dim);font-weight:400;text-transform:none;letter-spacing:0">— from policy_library/ · add via <code>dex_scale policy add</code></span>
      <span onclick="loadPolicies()" style="cursor:pointer;color:var(--blue);font-weight:600;text-transform:none;letter-spacing:0;font-size:11px;padding:4px 10px;border:1px solid var(--blue);border-radius:6px;margin-left:auto;user-select:none">↻ Refresh</span>
    </div>
    <div id="policies-tbl"><div class="empty-state" style="padding:20px;color:var(--dim)">Click Policy Library tab to load.</div></div>
  </div>
</div>

<!-- Tab: Tasks — one row per task: registration, experiment configs, policies, runs, actions -->
<div class="tab-content" id="tab-tasks">
<div class="sec">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px">
    <div class="sec-t" style="margin:0">Tasks <span id="tasks-meta" style="font-weight:400;text-transform:none;letter-spacing:0;color:var(--dim)"></span></div>
    <div style="display:flex;gap:8px;align-items:center">
      <input class="modal-i" id="tasks-filter" placeholder="filter…" style="width:220px" oninput="renderTasks(window._tasks)">
      <button class="add-btn" style="margin-top:0" onclick="loadTasks(true)">↻ Refresh</button>
    </div>
  </div>
  <div id="tasks-tbl"><div class="empty-state">Click the Tasks tab to load.</div></div>
</div>
</div>

<!-- Launch modal -->
<div class="modal" id="lModal"><div class="modal-c" style="min-width:520px">
  <div class="modal-t">Launch Experiment</div>
  <div class="modal-f"><div class="modal-l">Config</div><input class="modal-i" id="lm-cfg" readonly></div>
  <div class="modal-f"><div class="modal-l">Servers</div><div id="lm-servers" style="display:flex;flex-wrap:wrap;gap:10px;font-size:12px"></div></div>
  <div class="modal-f"><div class="modal-l">Overrides <span style="font-weight:400;color:var(--dim)">(one <code>key=value</code> per line, passed as --set)</span></div>
    <textarea class="modal-i" id="lm-set" rows="3" style="resize:vertical" placeholder="name=my_run_8000&#10;per_node.envs_per_rollout=2048"></textarea></div>
  <div style="font-size:12px;color:var(--dim);margin:4px 0 10px"><label><input type="checkbox" id="lm-reuse"> rollout stage: reuse</label></div>
  <div class="modal-r" id="lm-r"></div>
  <div class="modal-btns"><button class="mbtn no" onclick="closeL()">Cancel</button>
    <button class="mbtn ok" onclick="submitL()">🚀 Launch</button></div>
</div></div>

<!-- Tab: Evaluation — deterministic checkpoint evaluations (eval/eval.json per run) -->
<div class="tab-content" id="tab-evaluation">
<div class="sec">
  <div class="sec-t">Policy Player <span style="font-weight:400;text-transform:none;letter-spacing:0;color:var(--dim)">· plays a checkpoint on the pool's recorder worker, streamed through rerun</span></div>
  <div class="player">
    <div class="player-form">
      <div class="modal-f"><div class="modal-l">Recorder</div><div id="pl-bound" class="modal-i" style="background:var(--bg);color:var(--dim)">…</div></div>
      <div class="modal-f"><div class="modal-l">Policy <span style="font-weight:400;color:var(--dim)">(library entry fills checkpoint + task)</span></div>
        <select class="modal-i" id="pl-lib" onchange="plPickLibrary()"><option value="">— custom —</option></select></div>
      <div class="modal-f"><div class="modal-l">Checkpoint</div><input class="modal-i" id="pl-ckpt" placeholder="logs/experiments/run/nn/best_x.pth  or  wandb:entity/project/run_id"></div>
      <div class="modal-f"><div class="modal-l">Task</div><input class="modal-i" id="pl-task" placeholder="Dextrah-KukaAllegro-Pose-Lift-Program"></div>
      <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px">
        <div class="modal-f"><div class="modal-l">Envs</div><input class="modal-i" id="pl-envs" value="4"></div>
        <div class="modal-f"><div class="modal-l">Episodes <span style="font-weight:400;color:var(--dim)">(0 = until stopped)</span></div><input class="modal-i" id="pl-eps" value="0"></div>
        <div class="modal-f"><div class="modal-l">Max steps</div><input class="modal-i" id="pl-steps" value="0"></div>
      </div>
      <div class="modal-f"><div class="modal-l">Viewer stride <span style="font-weight:400;color:var(--dim)">(stream every Nth sim step; 3 ≈ 20 Hz)</span></div><input class="modal-i" id="pl-stride" value="3"></div>
      <div class="modal-f"><div class="modal-l">Setup scripts <span style="font-weight:400;color:var(--dim)">(space-separated, task registration)</span></div>
        <input class="modal-i" id="pl-setup" placeholder="e.g. scripts/workflows/register_dex_tasks.py (empty = core Isaac Lab task)"></div>
      <div class="modal-f"><div class="modal-l">Env overrides (space-separated <code>env.*=value</code>, YAML values)</div>
        <input class="modal-i" id="pl-env" placeholder="e.g. env.assist_cfg.initial_scale=0   or   pin:dex=origin/my/feature"></div>
      <div class="modal-f"><div class="modal-l">Record mp4 source <span style="font-weight:400;color:var(--dim)">(optional)</span></div>
        <input class="modal-i" id="pl-video" placeholder="sensor:tiled_camera:rgb  |  visualizer:kit"></div>
      <div style="display:flex;gap:14px;font-size:12px;color:var(--dim);margin:4px 0 10px">
        <label><input type="checkbox" id="pl-reuse" checked> reuse stage</label>
        <label title="pin dex (with its dex_tensors) / fabrics-sim to the commits the run recorded"><input type="checkbox" id="pl-replay"> replay on recorded revision</label>
        <span title="Plays are paced to half real time so a shared GPU and the viewer stream stay light">playback: ½ speed</span>
      </div>
      <div style="display:flex;gap:8px;align-items:center">
        <button class="mbtn ok" onclick="plPlay()">▶ Play</button>
        <button class="mbtn no" onclick="plStop()">■ Stop</button>
        <span id="pl-msg" style="font-size:12px;color:var(--dim)"></span>
      </div>
    </div>
    <div class="player-live">
      <div id="pl-status" class="preview-head" style="margin-bottom:6px"></div>
      <div id="pl-err" class="ev-err" style="display:none;margin:0 0 8px"></div>
      <div id="pl-live"><div class="job-section-placeholder">No recorder worker answered.<br>Start the pool with <code>dex_scale serve --gpus ... --recorder GPU:IDX</code>.</div></div>
    </div>
  </div>
</div>
<div class="sec">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px">
    <div class="sec-t" style="margin:0">Policy Evaluation <span id="eval-meta" style="font-weight:400;text-transform:none;letter-spacing:0;color:var(--dim)"></span></div>
    <button class="add-btn" style="margin-top:0" onclick="loadEvaluations(true)">↻ Refresh</button>
  </div>
  <div id="eval-grid" class="eval-grid"><div class="empty-state">Click the Evaluation tab to load.</div></div>
</div>
</div>

<!-- Worker detail modal -->
<div class="modal" id="wModal"><div class="modal-c" style="min-width:480px">
  <div class="modal-t" id="wm-title">Worker</div>
  <div id="wm-body">Loading...</div>
  <div class="modal-btns"><button class="mbtn no" onclick="closeW()">Close</button></div>
</div></div>

<!-- Add task modal -->
<div class="modal" id="aModal"><div class="modal-c">
  <div class="modal-t">Add Rollout Task</div>
  <div class="modal-f"><div class="modal-l">Experiment</div><input class="modal-i" id="am-exp" readonly></div>
  <div class="modal-f"><div class="modal-l">Task</div>
    <select class="modal-i" id="am-task" onchange="amTaskChange()"></select>
    <input class="modal-i" id="am-custom" placeholder="Custom task name..." style="display:none;margin-top:4px">
  </div>
  <div class="modal-f"><div class="modal-l">Per-Task Args <span style="font-weight:400;color:var(--dim)">(editable)</span></div>
    <textarea class="modal-i" id="am-args" rows="3" style="resize:vertical"
      placeholder="env.foo=True&#10;env.bar=0.01"></textarea>
  </div>
  <div class="modal-f"><div class="modal-l">GPU</div><input class="modal-i" id="am-gpu" placeholder="cuda:2"></div>
  <div class="modal-r" id="am-r"></div>
  <div class="modal-btns"><button class="mbtn no" onclick="closeA()">Cancel</button>
    <button class="mbtn ok" onclick="submitA()">Add Task</button></div>
</div></div>

<!-- Evaluate-now modal -->
<div class="modal" id="eModal"><div class="modal-c">
  <div class="modal-t">Evaluate Newest Checkpoint</div>
  <div class="modal-f"><div class="modal-l">Experiment</div><input class="modal-i" id="em-exp" readonly></div>
  <div class="modal-f"><div class="modal-l">Server</div><input class="modal-i" id="em-srv" readonly></div>
  <div class="modal-f"><div class="modal-l">Episodes</div><input class="modal-i" id="em-eps" placeholder="experiment default"></div>
  <div class="modal-f"><div class="modal-l">Envs</div><input class="modal-i" id="em-envs" placeholder="experiment default"></div>
  <div class="modal-f"><div class="modal-l">Video source <span style="font-weight:400;color:var(--dim)">(Isaac Lab recorder; blank = none)</span></div>
    <input class="modal-i" id="em-video" placeholder="visualizer:kit  |  sensor:tiled_camera:rgb"></div>
  <div class="modal-f"><div class="modal-l">Success key</div><input class="modal-i" id="em-key" placeholder="in_success_region"></div>
  <div class="modal-f"><div class="modal-l">GPU</div><input class="modal-i" id="em-gpu" placeholder="any idle worker"></div>
  <div class="modal-r" id="em-r"></div>
  <div class="modal-btns"><button class="mbtn no" onclick="closeE()">Cancel</button>
    <button class="mbtn ok" onclick="submitE()">▶ Evaluate</button></div>
</div></div>

<script>
function toggleJobSection(btn, id) {
    const el = document.getElementById(id);
    if (el.classList.contains('open')) {
        el.classList.remove('open');
    } else {
        el.classList.add('open');
    }
}

function switchTab(id) {
    document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
    document.getElementById('tab-' + id).classList.add('active');
    event.target.closest('.nav-tab').classList.add('active');
}

function togglePause(btn, name) {
    const isPaused = btn.classList.contains('paused');
    if (isPaused) {
        btn.classList.remove('paused');
        btn.innerHTML = '<span class="icon">⏸</span> Pause Learner';
        btn.title = 'Pause learner training';
    } else {
        btn.classList.add('paused');
        btn.innerHTML = '<span class="icon">▶</span> Resume Learner';
        btn.title = 'Resume learner training';
    }
    // TODO: wire to backend pause/resume API
}

let _jc={};
function fmt(v){if(!v)return'—';if(v>=1e6)return(v/1e6).toFixed(1)+'M';if(v>=1e3)return(v/1e3).toFixed(0)+'k';return''+v}

function closeW(){document.getElementById('wModal').className='modal'}
function closeA(){document.getElementById('aModal').className='modal'}

function openW(server,port,gpu){
  document.getElementById('wm-title').textContent=server+' · GPU '+gpu+' Worker (port '+port+')';
  document.getElementById('wm-body').innerHTML='<div style="color:var(--dim)">Loading...</div>';
  document.getElementById('wModal').className='modal open';
  fetch('/api/worker_detail?server='+encodeURIComponent(server)+'&port='+port).then(r=>r.json()).then(d=>{
    if(d.error){document.getElementById('wm-body').innerHTML='<div style="color:var(--red)">'+d.error+'</div>';return}
    const g=d.gpu||{},p=d.process||{};
    const paths=(d.paths||[]).filter(x=>!x.includes('/lib/python')&&!x.includes('site-packages')&&x.length>1);
    let h='<div class="wd-grid">';
    h+='<div class="wd-box"><div class="wd-label">Status</div><div class="wd-val" style="color:'+(d.is_busy?'var(--nv)':'var(--blue)')+'">'+
      (d.is_busy?'Busy':'Idle')+'</div>'+(d.currently_executing?'<div class="wd-sub">'+d.currently_executing+'</div>':'')+'</div>';
    if(g.memory_used_mb!=null){const pct=Math.round(g.memory_used_mb/g.memory_total_mb*100);
      h+='<div class="wd-box"><div class="wd-label">GPU Memory</div><div class="wd-val" style="color:var(--orange)">'+pct+'%</div>'+
        '<div class="wd-sub">'+Math.round(g.memory_used_mb)+' / '+Math.round(g.memory_total_mb)+' MB</div></div>';}
    if(g.utilization!=null)h+='<div class="wd-box"><div class="wd-label">GPU Util</div><div class="wd-val" style="color:var(--nv)">'+g.utilization+'%</div></div>';
    h+='<div class="wd-box"><div class="wd-label">Process</div><div class="wd-val" style="font-size:14px">PID '+d.pid+'</div>'+
      '<div class="wd-sub">'+Math.round(p.memory_mb||0)+' MB RAM • '+( p.num_threads||0)+' threads</div></div>';
    h+='</div>';
    if(paths.length){h+='<div class="modal-l">Installed Paths</div><div class="wd-paths">';
      paths.forEach(x=>{h+='<div class="wd-path">'+x+'</div>'});h+='</div>';}
    document.getElementById('wm-body').innerHTML=h;
  }).catch(e=>{document.getElementById('wm-body').innerHTML='<div style="color:var(--red)">'+e+'</div>'});
}

function openA(name){
  document.getElementById('am-exp').value=name;
  document.getElementById('am-gpu').value='';
  document.getElementById('am-custom').style.display='none';
  document.getElementById('am-custom').value='';
  document.getElementById('am-r').className='modal-r';
  const j=_jc[name]||{},sel=document.getElementById('am-task'),pta=j.per_task_args||{},tim=j.task_index_map||{};
  sel.innerHTML='';
  const known=Object.keys(tim).length?Object.keys(tim):Object.keys(pta);
  known.forEach(t=>{const o=document.createElement('option');o.value=t;o.textContent=t;sel.appendChild(o)});
  const co=document.createElement('option');co.value='__c__';co.textContent='— Custom —';sel.appendChild(co);
  amTaskChange();
  document.getElementById('aModal').className='modal open';
}
function amTaskChange(){
  const s=document.getElementById('am-task'),n=document.getElementById('am-exp').value,j=_jc[n]||{},pta=j.per_task_args||{};
  document.getElementById('am-custom').style.display=s.value==='__c__'?'block':'none';
  const a=document.getElementById('am-args');
  if(s.value!=='__c__'&&pta[s.value]){
    const v=pta[s.value];a.value=Array.isArray(v)?v.join('\n'):Object.entries(v).map(([k,x])=>k+'='+x).join('\n');
  }else a.value='';
}
function submitA(){
  const exp=document.getElementById('am-exp').value,sel=document.getElementById('am-task');
  const task=sel.value==='__c__'?document.getElementById('am-custom').value:sel.value;
  const gpu=document.getElementById('am-gpu').value,args=document.getElementById('am-args').value.trim();
  const r=document.getElementById('am-r');
  if(!task||!gpu){r.className='modal-r err';r.textContent='Fill in all fields';return}
  r.className='modal-r';r.textContent='Submitting...';r.style.display='block';r.style.color='var(--dim)';
  fetch('/api/add_rollout',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({experiment_name:exp,task,gpu,per_task_args:args?args.split('\n').filter(l=>l.trim()):[]})
  }).then(x=>x.json()).then(d=>{
    if(d.status==='success'){r.className='modal-r ok';r.textContent='Added! '+(d.stdout||'');setTimeout(closeA,2000)}
    else{r.className='modal-r err';r.textContent=d.stderr||d.stdout||'Failed'}
  }).catch(e=>{r.className='modal-r err';r.textContent=''+e});
}

function buildSummary(build){
  const b=build||{},loaded=b.revision,disk=b.disk_revision;
  const short=v=>v?String(v).slice(0,12)+(String(v).includes('-')?' + edits':''):'unknown';
  return '<div class="srv-deps"><span class="dep" title="'+esc(loaded||'unknown')+'">DexScale loaded <b>'+esc(short(loaded))+'</b></span>'+
    '<span class="dep" title="'+esc(disk||'unknown')+'">checkout <b>'+esc(short(disk))+'</b></span>'+
    (loaded&&disk&&loaded!==disk?'<span class="dep" style="color:var(--orange)">checkout changed</span>':'')+'</div>';
}
function adrSummary(job,now=Date.now()/1000){
  const m=job.metrics||{},values=Object.entries(m.adr||{}).filter(([,v])=>typeof v==='number'&&Number.isFinite(v));
  if(!values.length)return '';
  const labels=Object.fromEntries(Object.entries(job.task_index_map||{}).map(([name,index])=>['task_'+index,name]));
  const ts=m.timestamp,age=typeof ts==='number'&&Number.isFinite(ts)&&ts>0?Math.max(0,now-ts):null;
  const freshness=age===null?'unknown age':(age>60?'stale · ':'')+Math.floor(age)+'s ago';
  return '<div class="job-tags">'+values.map(([key,value])=>{
    const parts=key.split('/'),task=parts.slice(1,-1).join('/'),label=labels[task]||task;
    const metric={adr:'ADR',adr_level:'ADR level',adr_num_increments:'ADR increments'}[parts.at(-1)]||parts.at(-1);
    return '<span class="jtag" title="'+esc(key)+'">'+esc(metric)+(label?' · '+esc(label):'')+': <b>'+Number(value.toFixed(2))+'</b></span>';
  }).join('')+'<span class="jtag" title="'+esc(age===null?'No metrics timestamp':new Date(ts*1000).toISOString())+'">'+freshness+'</span></div>';
}
function rewardWarning(m){
  return m.reward_nonfinite?'<span style="color:var(--red)">Non-finite</span>':'';
}
function rewardLabel(m,now=Date.now()/1000){
  if(m.reward==null&&!m.reward_nonfinite)return 'Reward';
  const ts=m.reward_timestamp,age=typeof ts==='number'&&Number.isFinite(ts)?Math.max(0,Math.floor(now-ts))+'s ago':'unknown age';
  const observed=m.reward_iteration==null?'Last observation update unknown':'Last observed at update '+m.reward_iteration;
  return '<span title="'+esc(observed)+'">Reward · '+age+'</span>';
}
function render(data){
  if(data.error)throw new Error(data.error);
  const sEl=document.getElementById('servers'),jEl=document.getElementById('jobs'),
    aEl=document.getElementById('agg'),stEl=document.getElementById('stats');
  sEl.innerHTML='';jEl.innerHTML='';aEl.innerHTML='';
  let busy=0,idle=0,down=0,tFps=0,tEnvs=0,tGpus=0;
  let allJobs=[];_jc={};

  data.servers.forEach(s=>{
    const sc=document.createElement('div');sc.className='srv';
    const w=s.workers_detail||[],claims=s.claims||{};
    const ok=!!s.data,wt=s.workers_total||0,wa=s.workers_available||0;
    tGpus+=wt;
    let dotClass='on',statusTxt='online';
    if(!ok){dotClass='off';statusTxt='unreachable';down++}
    else if(wa<wt&&!s.jobs.length&&!s.scripts.length){dotClass='starting';statusTxt='starting';idle++}
    else if(s.jobs.length||Object.keys(claims).length||s.scripts.length){statusTxt='busy';busy++}
    else{statusTxt='idle';idle++}

    // Build GPU → rollout info map from all jobs on this server
    const gpuRolloutMap={};
    // GPU id → job that owns it as a *learner*. Populated from the
    // orchestrator's explicit ``learner_gpu`` field so the dashboard
    // can label cards correctly during startup, BEFORE rollouts have
    // registered themselves into ``j.rollouts``. Without this, every
    // claimed-but-not-yet-rollout GPU defaulted to "Learner", which
    // was wrong for the rollout GPUs.
    const gpuLearnerMap={};
    s.jobs.forEach(j=>{
      const epr=j.envs_per_rollout||0;
      (j.rollouts||[]).forEach(r=>{
        const rgpu=r.gpu?r.gpu.replace('cuda:',''):'';
        if(rgpu)gpuRolloutMap[rgpu]={task:(r.task||''),
          fullTask:r.task||'',envs:epr,job:j.experiment_name||j.name||'',status:r.status||''};
      });
      if(j.learner_gpu){
        const lgpu=j.learner_gpu.replace('cuda:','');
        gpuLearnerMap[lgpu]={job:j.experiment_name||j.name||''};
      }
    });

    // GPU cards
    let gpuHtml='<div class="gpu-grid">';
    w.forEach(gw=>{
      const gid=gw.gpu,claimed=claims[String(gid)]||null,isBusy=gw.is_busy||claimed;
      const ri=gpuRolloutMap[String(gid)];
      const li=gpuLearnerMap[String(gid)];
      const port=gw.port||0;
      let taskLabel='idle',envLabel='',metaLabel='Available';
      if(ri){
        taskLabel=ri.task||'Rollout';
        envLabel=ri.envs?fmt(ri.envs)+' envs':'';
        metaLabel=ri.job+(gw.uptime>60?' • '+Math.floor(gw.uptime/60)+'m':'');
      }else if(li){
        // Explicit learner mapping wins — accurate from the moment
        // the orchestrator publishes its state, even before any
        // rollout has registered.
        taskLabel='Learner';
        metaLabel=li.job+(gw.uptime>60?' • '+Math.floor(gw.uptime/60)+'m':'');
      }else if(claimed){
        // Claimed but neither a known rollout nor the learner — must
        // be a rollout GPU whose worker hasn't registered yet.
        taskLabel='Rollout (starting)';
        metaLabel=claimed+(gw.uptime>60?' • '+Math.floor(gw.uptime/60)+'m':'');
      }else if(isBusy){
        taskLabel='Busy';
        metaLabel='Running'+(gw.uptime>60?' • '+Math.floor(gw.uptime/60)+'m':'');
      }
      gpuHtml+='<div class="gpu '+(isBusy?'busy':'idle')+'"'+(port?' onclick="openW(\''+s.server+'\','+port+','+gid+')"':'')+'>'+
        '<div class="gpu-id">GPU '+gid+(envLabel?' <span style="font-weight:700;color:var(--orange);font-size:12px;margin-left:4px">'+envLabel+'</span>':'')+
        '</div>'+
        '<div class="gpu-task">'+(isBusy?taskLabel:'Idle — ready')+'</div>'+
        '<div class="gpu-meta">'+metaLabel+'</div>'+
        '</div>';
    });
    if(w.length===0&&ok)gpuHtml+='<div class="gpu idle"><div class="gpu-id">No workers</div><div class="gpu-meta">Starting up...</div></div>';
    gpuHtml+='</div>';

    // Deps
    let depsHtml='';
    if(s.deps&&s.deps.length){
      depsHtml='<div class="srv-deps">';
      s.deps.slice(0,6).forEach(d=>{const n=d.path.split('/').pop();
        depsHtml+='<span class="dep"><b>'+n+'</b>@'+(d.branch||'?')+'</span>'});
      if(s.deps.length>6)depsHtml+='<span class="dep">+'+(s.deps.length-6)+' more</span>';
      depsHtml+='</div>';}

    const osmoLink = s.osmo_url
      ? '<a href="'+esc(s.osmo_url)+'" target="_blank" title="View on OSMO ('+esc(s.workflow_name)+')" '+
          'style="margin-left:8px;font-size:11px;color:var(--blue);text-decoration:none;font-weight:600">↗ OSMO</a>'
      : '';
    sc.innerHTML=
      '<div class="srv-hdr"><div class="srv-dot '+dotClass+'"></div>'+
      '<div class="srv-name">'+s.server+osmoLink+'</div>'+
      '<div class="srv-info">'+wa+'/'+wt+' workers • '+statusTxt+'</div>'+
      '<div class="srv-actions">'+
        '<button class="sbtn" title="Restart this server\'s worker pool (POST /pool/restart)" onclick="restartPool(\''+s.server+'\',this)">↻ pool</button>'+
        '<button class="sbtn danger" title="'+(s.workflow_name?'Cancel OSMO workflow '+s.workflow_name:'Stop this local server')+'" onclick="killServer(\''+s.server+'\',this)">✖ kill</button>'+
      '</div></div>'+
      buildSummary(s.build)+gpuHtml+depsHtml;
    sEl.appendChild(sc);
    window._srvWf=window._srvWf||{};window._srvWf[s.server]=s.workflow_name||null;

    // Collect jobs — also forward the host server's OSMO URL onto each
    // job so the Jobs / Home tabs can render a link without having to
    // re-resolve the server later.
    s.jobs.forEach(j=>{j._srv=s.server;j._osmo_url=s.osmo_url;j._wf_name=s.workflow_name;
      const n=j.experiment_name||j.name;_jc[n]=j;allJobs.push(j)});
    // A node without the orchestrator record (rank>0 of a multi-node job, or a job still
    // starting) only has standalone scripts: one placeholder per RUN, which coalesces into
    // the rank-0 card below when that exists.
    if(!s.jobs.length&&s.script_runs&&s.script_runs.length)
      s.script_runs.forEach(r=>{allJobs.push({experiment_name:r.run_name,run_name:r.run_name,_srv:s.server,
        _osmo_url:s.osmo_url,_wf_name:s.workflow_name,_starting:true,_scripts:r.scripts,metrics:{}})});
  });

  // Coalesce multi-node DDP duplicates. Every node in a DDP run writes
  // its own orchestrator.json with the same run_name, but only the
  // rank-0 host has a populated metrics.json (and the W&B URL). Show
  // one card per run_name, preferring the entry with live metrics.
  // Merge contributing servers/OSMO links so the card lists every node
  // backing the run.
  const _coal={};
  allJobs.forEach(j=>{
    const key=j.run_name||j.experiment_name||j.name;
    if(!key){return;}
    const hasMetrics=j.metrics&&(j.metrics.reward!=null||j.metrics.reward_nonfinite);
    const prev=_coal[key];
    if(!prev){
      j._srvs=[j._srv];
      j._osmo_urls=j._osmo_url?[{url:j._osmo_url,wf:j._wf_name,srv:j._srv}]:[];
      _coal[key]=j;
      return;
    }
    if(!prev._srvs.includes(j._srv))prev._srvs.push(j._srv);
    if(j._osmo_url&&!prev._osmo_urls.some(o=>o.url===j._osmo_url)){
      prev._osmo_urls.push({url:j._osmo_url,wf:j._wf_name,srv:j._srv});
    }
    const prevHasMetrics=prev.metrics&&(prev.metrics.reward!=null||prev.metrics.reward_nonfinite);
    if(hasMetrics&&!prevHasMetrics){
      // The new entry has the rank-0 metrics — promote it, but preserve
      // the merged server / OSMO lists we've already accumulated.
      j._srvs=prev._srvs; j._osmo_urls=prev._osmo_urls;
      _coal[key]=j;
    }
  });
  allJobs=Object.values(_coal);

  // Jobs
  if(!allJobs.length)jEl.innerHTML='<div class="empty">No active jobs. Launch with <code>dex_scale launch config.py --servers HOST</code></div>';
  allJobs.forEach((j,idx)=>{
    const m=j.metrics||{},n=j.experiment_name||j.name||'?',starting=j._starting;
    const rew=rewardWarning(m)||(m.reward!=null?parseFloat(m.reward).toFixed(1):'—');
    const fps=fmt(m.fps),it=m.iteration||0,maxIt=m.max_iterations||0,prog=m.progress||0;
    const envs=j.total_envs||0,rollouts=j.total_rollouts||0;
    const tc=j.task_rollout_counts||{};
    if(m.fps)tFps+=m.fps;tEnvs+=envs;

    // ETA — wall-clock based: elapsed since first metrics write /
    // observed progress fraction. Self-corrects as the run accumulates
    // iterations. Skipped while progress is too small to be meaningful.
    let etaHtml='';
    if(m.start_time&&m.progress>=0.005&&maxIt>it){
      const elapsed=(Date.now()/1000)-m.start_time;
      const total_est=elapsed/m.progress;
      const sec=Math.max(total_est-elapsed,0);
      const h=Math.floor(sec/3600),mn=Math.floor(sec%3600/60);
      etaHtml='<span class="jtag" style="border-color:var(--nv)">ETA: <b style="color:var(--nv)">'+(h?h+'h ':'')+(mn)+'m</b></span>';
    }

    // Task bars
    let tbHtml='';
    if(Object.keys(tc).length>1){tbHtml='<div class="task-bars">';
      Object.entries(tc).forEach(([t,c])=>{const pct=Math.round(c/rollouts*100);
        tbHtml+='<div class="tbar"><span class="tbar-name">'+t+'</span>'+
          '<div class="tbar-bg"><div class="tbar-fg" style="width:'+pct+'%"></div></div>'+
          '<span class="tbar-ct">'+c+' rollout'+(c>1?'s':'')+'</span></div>'});
      tbHtml+='</div>';}

    const tasks=Object.entries(tc).map(([t,c])=>t+'('+c+')').join(', ');
    const gpus=(j.gpu_ids||[]).join(',');

    const card=document.createElement('div');card.className='job';
    card.innerHTML=
      '<div class="job-hdr"><div><div class="job-name">'+n+'</div>'+
        (j.run_name?'<div class="job-run">'+j.run_name+'</div>':'')+'</div>'+
        '<div class="job-badge">'+(starting?'◐ Starting':'● Running')+'</div></div>'+
      '<div class="job-metrics">'+
        '<div class="jm"><div class="jm-v rew">'+rew+'</div><div class="jm-l">'+rewardLabel(m)+'</div></div>'+
        '<div class="jm"><div class="jm-v fps">'+fps+'</div><div class="jm-l">FPS</div></div>'+
        '<div class="jm"><div class="jm-v it">'+fmt(it)+'</div><div class="jm-l">Iteration</div></div>'+
        '<div class="jm"><div class="jm-v env">'+fmt(envs)+'</div><div class="jm-l">Envs</div></div>'+
      '</div>'+
      (maxIt>0?'<div class="pbar"><div class="pbar-bg"><div class="pbar-fg" style="width:'+prog*100+'%"></div></div>'+
        '<div class="pbar-t"><span>'+it+' / '+fmt(maxIt)+'</span><span class="pct">'+Math.round(prog*100)+'%</span></div></div>':'')+
      tbHtml+adrSummary(j)+
      '<div class="job-tags">'+
        '<span class="jtag">Learner: <b>'+(j.learner_name||'?')+'</b></span>'+
        '<span class="jtag">Rollout: <b>'+(j.rollout_name||'?')+'</b></span>'+
        (tasks&&Object.keys(tc).length<=1?'<span class="jtag">Task: <b>'+tasks+'</b></span>':'')+
        (gpus?'<span class="jtag">GPUs: <b>'+gpus+'</b></span>':'')+
        (rollouts?'<span class="jtag">Rollouts: <b>'+rollouts+'</b></span>':'')+
        '<span class="jtag">Server'+((j._srvs&&j._srvs.length>1)?'s':'')+': <b>'+
          ((j._srvs&&j._srvs.length)?j._srvs.join(', '):j._srv)+'</b></span>'+
        etaHtml+
        ((j._osmo_urls&&j._osmo_urls.length)
          ? j._osmo_urls.map(o=>'<a href="'+esc(o.url)+'" target="_blank" class="jtag" '+
              'style="text-decoration:none;border-color:var(--blue);cursor:pointer" '+
              'title="'+esc(o.wf||'')+' • '+esc(o.srv)+'">'+
              '↗ <b style="color:var(--blue)">OSMO</b>'+
              (j._osmo_urls.length>1?' <span style="opacity:.7">('+o.srv.split(':')[1]+')</span>':'')+
              '</a>').join('')
          : (j._osmo_url?'<a href="'+esc(j._osmo_url)+'" target="_blank" class="jtag" '+
              'style="text-decoration:none;border-color:var(--blue);cursor:pointer" '+
              'title="'+esc(j._wf_name||'')+'">'+
              '↗ <b style="color:var(--blue)">OSMO</b></a>':''))+
        (/^https?:\/\//i.test(m.wandb_url||'')?'<a href="'+esc(m.wandb_url)+'" target="_blank" class="jtag" style="text-decoration:none;border-color:var(--yellow);cursor:pointer">'+
          '📊 <b style="color:var(--yellow)">W&B</b></a>':'')+
      '</div>'+
      (!starting?
        '<div class="job-actions">'+
          '<button class="pause-btn" onclick="togglePause(this,\''+n+'\')" title="Pause/Resume learner training">'+
            '<span class="icon">⏸</span> Pause Learner</button>'+
          '<button class="add-btn" style="margin-top:0" onclick="openA(\''+n+'\')">+ Add Rollout Task</button>'+
          '<button class="add-btn" style="margin-top:0;color:var(--purple)" onclick="openE(\''+n+'\',\''+(j._srv||'')+'\')">▶ Evaluate now</button>'+
        '</div>'+
        '<div class="job-expand">'+
          '<button class="job-expand-btn" onclick="toggleJobSection(this,\'prev_'+idx+'\')"><span class="dot" style="background:var(--purple)"></span> Policy Preview</button>'+
        '</div>'+
        '<div class="job-section" id="prev_'+idx+'">'+
          '<div class="job-section-title">🎬 Policy Preview</div>'+renderPreview(j)+
        '</div>'
      :'');
    jEl.appendChild(card);
  });

  // Agg
  aEl.innerHTML=
    '<div class="agg-c"><div class="agg-v fps">'+fmt(tFps)+'</div><div class="agg-l">Total FPS</div></div>'+
    '<div class="agg-c"><div class="agg-v jobs">'+allJobs.length+'</div><div class="agg-l">Jobs</div></div>'+
    '<div class="agg-c"><div class="agg-v gpu">'+tGpus+'</div><div class="agg-l">GPU Workers</div></div>'+
    '<div class="agg-c"><div class="agg-v env">'+fmt(tEnvs)+'</div><div class="agg-l">Environments</div></div>';

  window._servers=data.servers.map(s=>s.server);
  const tot=data.servers.length;
  stEl.innerHTML='<span class="v">'+tot+'</span> servers • <span class="v g">'+busy+'</span> busy • <span class="v b">'+idle+'</span> idle'+
    (down?' • <span class="v r">'+down+'</span> down':'');
  document.getElementById('ts').textContent=new Date().toLocaleTimeString();
  document.getElementById('nav-jobs').textContent=allJobs.length;
  document.getElementById('nav-srvs').textContent=tot;

  // ─────────────────────── Home tab population ───────────────────────
  renderHome(data, {busy, idle, down, tot, tGpus, tFps, tEnvs, allJobs});
}

function renderHome(data, agg){
  // Zone 1 — pulse strip. Single line per metric, "big number + qualifier".
  // "In use" = workers_total - workers_available per server. Don't use
  // s.claims here — claims only contains *explicit* job→GPU assignments,
  // and many busy workers (running scripts, learner subprocs) never
  // appear there, so derived-from-claims always undercounts.
  const gpusFree = (data.servers||[]).reduce((sum, s) =>
    sum + (s.workers_available||0), 0);
  const gpusBusy = Math.max(0, agg.tGpus - gpusFree);
  const pulseEl = document.getElementById('home-pulse');
  pulseEl.innerHTML =
    '<div class="pulse-c"><div class="pulse-l">Cluster</div>'+
      '<div class="pulse-v"><span class="big">'+agg.tot+'</span> servers '+
      '<span class="dim">·</span> <span class="g">'+agg.busy+'</span> busy '+
      '<span class="dim">·</span> <span class="b">'+agg.idle+'</span> idle'+
      (agg.down?' <span class="dim">·</span> <span class="r">'+agg.down+'</span> down':'')+'</div></div>'+
    '<div class="pulse-c"><div class="pulse-l">GPUs</div>'+
      '<div class="pulse-v"><span class="big">'+agg.tGpus+'</span> total '+
      '<span class="dim">·</span> <span class="g">'+gpusBusy+'</span> in use '+
      '<span class="dim">·</span> <span class="b">'+gpusFree+'</span> free</div></div>'+
    '<div class="pulse-c"><div class="pulse-l">Jobs</div>'+
      '<div class="pulse-v"><span class="big">'+agg.allJobs.length+'</span> running '+
      '<span class="dim">·</span> '+fmt(agg.tEnvs)+' envs '+
      '<span class="dim">·</span> '+fmt(agg.tFps)+' fps</div></div>';

  // Zone 2 — active jobs compact cards. Each card links to the Jobs tab.
  const hjEl = document.getElementById('home-jobs');
  if (!agg.allJobs.length) {
    hjEl.innerHTML = '<div class="empty-state">No jobs running. Use Quick Actions to launch one.</div>';
  } else {
    hjEl.innerHTML = '';
    agg.allJobs.forEach(j => {
      const m = j.metrics || {};
      const name = j.experiment_name || j.name || '?';
      const it = m.iteration || 0, maxIt = m.max_iterations || 0;
      const prog = m.progress || 0;
      const rew = rewardWarning(m)||(m.reward != null ? parseFloat(m.reward).toFixed(0) : '—');
      const fps = fmt(m.fps);
      const starting = j._starting;
      // best_scores from CheckpointManager.best_scores — golden cup on winners
      // (runs with a banked best). Just the cup + best value; the per-bucket
      // [adrN] label + bucket count were misread as live ADR (live ADR is the
      // agent-board ADR column / W&B num_adr_increases), so they're dropped.
      const bs = m.best_scores || {}, bk = Object.keys(bs);
      const top = bk.length ? bk.reduce((a, b) => +bs[a] > +bs[b] ? a : b) : null;
      const bestBadge = top ? ` · 🏆 ${(+bs[top]).toFixed(2)}` : '';

      // ETA — wall-clock based, same as Jobs tab.
      let etaTxt = '';
      if (m.start_time && m.progress >= 0.005 && maxIt > it) {
        const elapsed = (Date.now()/1000) - m.start_time;
        const total_est = elapsed / m.progress;
        const sec = Math.max(total_est - elapsed, 0);
        const h = Math.floor(sec/3600), mn = Math.floor(sec%3600/60);
        etaTxt = (h ? h+'h ' : '') + mn + 'm';
      }

      const card = document.createElement('div');
      card.className = 'hj';
      card.style.cursor = 'pointer';
      card.onclick = () => switchTab('jobs');
      const osmoBadge = j._osmo_url
        ? ' · <a href="'+esc(j._osmo_url)+'" target="_blank" '+
            'style="color:var(--blue);text-decoration:none;font-weight:700" '+
            'onclick="event.stopPropagation()" title="'+esc(j._wf_name||'')+'">↗ OSMO</a>'
        : '';
      const wandbBadge = /^https?:\/\//i.test(m.wandb_url||'')
        ? ' · <a href="'+esc(m.wandb_url)+'" target="_blank" '+
            'style="color:var(--yellow);text-decoration:none;font-weight:700" '+
            'onclick="event.stopPropagation()" title="Open W&amp;B run">📊 W&amp;B</a>'
        : '';
      card.innerHTML =
        '<div class="hj-hdr">'+
          '<div>'+
            '<div class="hj-name">'+name+'</div>'+
            '<div class="hj-tag">'+(j._srv||'?')+' · '+(j.learner_name||'?')+' / '+(j.rollout_name||'?')+osmoBadge+wandbBadge+bestBadge+
            (starting?' · <span style="color:var(--yellow)">starting</span>':'')+'</div>'+
          '</div>'+
          (etaTxt ? '<div class="hj-eta">ETA '+etaTxt+'</div>' : '')+
        '</div>'+
        '<div class="hj-metrics">'+
          '<div><b>'+rew+'</b>'+rewardLabel(m)+'</div>'+
          '<div><b>'+fps+'</b>fps</div>'+
          '<div><b>'+fmt(it)+'</b>iter'+(maxIt?' / '+fmt(maxIt):'')+'</div>'+
        '</div>'+
        (maxIt > 0
          ? '<div class="hj-bar"><div class="hj-bar-fg" style="width:'+(prog*100).toFixed(1)+'%"></div></div>'
          : '');
      hjEl.appendChild(card);
    });
  }

  // Zone 5 — alerts. Computed from current data; only shown when non-empty.
  const alerts = computeAlerts(data);
  const alertsSec = document.getElementById('home-alerts-sec');
  const alertsEl = document.getElementById('home-alerts');
  if (alerts.length) {
    alertsSec.style.display = '';
    alertsEl.innerHTML = '';
    alerts.forEach(a => {
      const row = document.createElement('div');
      row.className = 'alert' + (a.severity === 'crit' ? ' crit' : '');
      row.innerHTML = '<span class="icon">'+(a.severity==='crit'?'⛔':'⚠')+'</span><span>'+a.msg+'</span>';
      alertsEl.appendChild(row);
    });
  } else {
    alertsSec.style.display = 'none';
  }

  // Zone 3 — recent activity feed. Placeholder until a /api/recent_runs endpoint
  // is added. We surface what we DO know from current state: starting servers
  // and unreachable servers as informational rows.
  const feedEl = document.getElementById('home-feed');
  const events = [];
  (data.servers||[]).forEach(s => {
    if (!s.data) events.push({icon:'bad', time:'—', msg:'<b>'+s.server+'</b> is unreachable', meta:''});
    else if (s.workers_available < s.workers_total && !s.jobs.length)
      events.push({icon:'warn', time:'—', msg:'<b>'+s.server+'</b> still starting up', meta:s.workers_available+'/'+s.workers_total+' workers'});
  });
  if (!events.length) {
    feedEl.innerHTML = '<div class="empty-state">No alerts. Recent run history coming soon.</div>';
  } else {
    feedEl.innerHTML = '';
    events.forEach(e => {
      const row = document.createElement('div');
      row.className = 'feed-row';
      row.innerHTML =
        '<span class="feed-icon '+e.icon+'">'+(e.icon==='ok'?'✓':e.icon==='bad'?'✗':'⚠')+'</span>'+
        '<span class="feed-time">'+e.time+'</span>'+
        '<span class="feed-msg">'+e.msg+'</span>'+
        '<span class="feed-meta">'+e.meta+'</span>';
      feedEl.appendChild(row);
    });
  }
}

function computeAlerts(data) {
  // Detect dep-version mismatches across servers: a dep on different
  // branches/commits across a pool usually means a re-setup is pending.
  // Surface as a single warning per dep with mismatched values.
  const alerts = [];
  const depMap = {};  // path -> Set of "branch#commit"
  (data.servers||[]).forEach(s => {
    (s.deps||[]).forEach(d => {
      const key = d.path;
      const val = (d.branch||'?') + '#' + (d.commit||'').slice(0,7);
      if (!depMap[key]) depMap[key] = new Set();
      depMap[key].add(val);
    });
  });
  Object.entries(depMap).forEach(([path, versions]) => {
    if (versions.size > 1) {
      const name = path.split('/').pop();
      alerts.push({severity:'warn', msg:'<b>'+name+'</b> has '+versions.size+' different versions across servers — re-run setup to align'});
    }
  });

  // Critical: any unreachable server.
  const unreachable = (data.servers||[]).filter(s => !s.data);
  if (unreachable.length) {
    alerts.push({severity:'crit',
      msg:unreachable.length+' server'+(unreachable.length>1?'s':'')+' unreachable: '+
        unreachable.map(s => '<b>'+s.server+'</b>').join(', ')});
  }
  return alerts;
}

function loadPolicies(){
  // Reads /api/policies (globs the policy library's <task>/<name>.yaml).
  // Each entry is a thin pointer + metrics snapshot; bytes stay on W&B.
  const escapeHtml = value => String(value).replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
  const webLink = value => {
    try {
      const url = new URL(value);
      return ['https:', 'http:'].includes(url.protocol) ? escapeHtml(url.href) : '';
    } catch { return ''; }
  };
  const el = document.getElementById('policies-tbl');
  el.innerHTML = '<div class="empty-state" style="padding:20px;color:var(--dim)">Loading…</div>';
  fetch('/api/policies').then(r=>r.json()).then(d=>{
    const rows = (d && d.policies) || [];
    document.getElementById('nav-pol').textContent = rows.length;
    if (!rows.length){
      el.innerHTML = '<div class="empty-state" style="padding:20px;color:var(--dim)">'
        + 'No policies yet. Add one with <code>dex_scale policy add &lt;name&gt; --wandb_run &lt;url&gt;</code>.'
        + '</div>';
      return;
    }
    // Mirrors policy.py::_capability_headline — strength is ADR x SR, never reward.
    const adrLevel = tag => /^adr\d+$/.test(tag) ? +tag.slice(3) : null;
    const headline = (m, b) => {
      if (!m) return '—';
      const adr = m['Info/num_adr_increases'] ?? m['Info/adr_num_increments'];
      const sr = m['Info/in_success_region'];
      const levels = Object.keys((b && b.scores) || {}).map(adrLevel).filter(x => x != null);
      const ceiling = levels.length ? Math.max(...levels) : null;
      const parts = [];
      if (adr != null && sr != null && ceiling) parts.push(`<b>CAP ${(Math.min(adr / ceiling, 1) * sr).toFixed(2)}</b>`);
      if (adr != null) parts.push(`ADR ${(+adr).toFixed(0)}`);
      if (sr != null) parts.push(`SR ${(+sr).toFixed(2)}`);
      if (parts.length) return parts[0] + (parts.length > 1 ? ` (${parts.slice(1).join(', ')})` : '');
      const k = Object.keys(m)[0];
      if (!k) return '—';
      const v = m[k];
      return `<b>${escapeHtml(k.split('/').pop())}</b>=${typeof v === 'number' ? (+v).toFixed(2) : escapeHtml(v)}`;
    };
    // best block from `policy add`: the picked Best/<group> bucket, else the hardest
    // level the run banked (what the trained-out checkpoint is judged against).
    const bestCell = b => {
      const scores = (b && b.scores) || {};
      const tags = Object.keys(scores);
      if (!tags.length) return '';
      let tag = b.picked;
      if (!tag) {
        const leveled = tags.filter(t => adrLevel(t) != null);
        tag = leveled.length ? leveled.reduce((a, t) => adrLevel(t) > adrLevel(a) ? t : a)
                             : tags.reduce((a, t) => scores[t] > scores[a] ? t : a);
      }
      const s = scores[tag] != null ? (+scores[tag]).toFixed(3) : '?';
      const more = tags.length > 1 ? ` <span style="color:var(--dim)">·${tags.length} buckets</span>` : '';
      return `<span style="color:var(--orange);font-weight:700">🏆 ${escapeHtml(tag)} ${s}</span>${more}`;
    };
    const rowsByTask = Object.create(null);
    rows.forEach(p => { (rowsByTask[p.task||'?'] = rowsByTask[p.task||'?'] || []).push(p); });
    let html = '<table style="width:100%;border-collapse:collapse;font-size:13px">'
      + '<thead><tr style="background:var(--bg);color:var(--dim);text-transform:uppercase;font-size:11px;letter-spacing:.5px">'
      +   '<th style="text-align:left;padding:8px 10px">Name</th>'
      +   '<th style="text-align:left;padding:8px 10px">Headline</th>'
      +   '<th style="text-align:left;padding:8px 10px">Best</th>'
      +   '<th style="text-align:right;padding:8px 10px">Iter</th>'
      +   '<th style="text-align:left;padding:8px 10px">Branch</th>'
      +   '<th style="text-align:left;padding:8px 10px">Date</th>'
      +   '<th style="text-align:left;padding:8px 10px">Links</th>'
      + '</tr></thead>';
    Object.keys(rowsByTask).sort().forEach(task => {
      html += `<tr><td colspan="7" style="background:var(--nvl);color:var(--nv2);font-weight:700;padding:8px 10px;font-size:11px;text-transform:uppercase;letter-spacing:.5px">${escapeHtml(task)}</td></tr>`;
      rowsByTask[task].forEach(p => {
        const tr = p.trained_on || {};
        const url = webLink(p.wandb_url);
        const wb = url ? `<a href="${url}" target="_blank" style="color:var(--yellow);text-decoration:none;font-weight:700">📊 W&amp;B ↗</a>` : '';
        const ckpt = p.checkpoint ? `<span title="${escapeHtml(p.checkpoint)}" style="color:var(--dim);font-family:monospace;font-size:11px;margin-left:8px">${escapeHtml(p.checkpoint.split(':').slice(0,3).join(':'))}…</span>` : '';
        html += '<tr style="border-top:1px solid var(--border)">'
          + `<td style="padding:8px 10px;font-weight:600">${escapeHtml(p.name||'?')}</td>`
          + `<td style="padding:8px 10px;color:var(--nv2)">${headline(p.metrics, p.best)}</td>`
          + `<td style="padding:8px 10px">${bestCell(p.best)}</td>`
          + `<td style="padding:8px 10px;text-align:right;font-family:monospace;color:var(--purple)">${escapeHtml(p.at_iter||'—')}</td>`
          + `<td style="padding:8px 10px;font-family:monospace;font-size:11px;color:var(--dim)">${escapeHtml(tr.branch||'?')}@${escapeHtml(tr.commit||'?')}</td>`
          + `<td style="padding:8px 10px;color:var(--dim);font-size:11px">${escapeHtml((tr.date||'').slice(0,10))}</td>`
          + `<td style="padding:8px 10px">${wb}${ckpt}</td>`
          + '</tr>';
      });
    });
    html += '</table>';
    el.innerHTML = html;
  }).catch(e => {
    el.innerHTML = '<div class="empty-state" style="padding:20px;color:var(--red)">Failed to load: '+escapeHtml(e)+'</div>';
  });
}

function loadHistory(forceFresh){
  // Fetched on tab activation + on explicit Refresh click. Server caches
  // for 30s; ``?fresh=1`` bypasses that. The active-job 5s poll does NOT
  // touch this endpoint — history changes slowly.
  const el = document.getElementById('history-tbl');
  const ageEl = document.getElementById('history-cache-age');
  el.innerHTML = '<div class="empty-state" style="padding:20px;color:var(--dim)">Loading…</div>';
  if (ageEl) ageEl.textContent = '';
  const url = forceFresh ? '/api/history?fresh=1' : '/api/history';
  fetch(url).then(r=>r.json()).then(d=>{
    if(d.error)throw new Error(d.error);
    const runs = (d && d.runs) || [];
    document.getElementById('nav-hist').textContent = runs.length;
    if (ageEl) {
      const age = d.cached_age_s;
      ageEl.textContent = (age != null && age > 0)
        ? `cached ${age}s ago`
        : 'fresh';
    }
    if (!runs.length){
      el.innerHTML = '<div class="empty-state" style="padding:20px;color:var(--dim)">'
        + 'No runs found. Each run\'s ``logs/experiments/&lt;run_name&gt;/orchestrator.json`` '
        + 'must be readable from at least one connected server.</div>';
      return;
    }
    const fmtTime = t => t ? new Date(t*1000).toLocaleString() : '?';
    const fmtDur = t => {
      if (!t) return '';
      const age = (Date.now()/1000) - t;
      if (age < 60) return Math.round(age) + 's ago';
      if (age < 3600) return Math.round(age/60) + 'm ago';
      if (age < 86400) return Math.round(age/3600) + 'h ago';
      return Math.round(age/86400) + 'd ago';
    };
    const rows = runs.map(r => {
      const statusTag = r.active
        ? '<span style="background:#e8f5d0;color:var(--nv2);padding:2px 8px;border-radius:8px;font-size:10px;font-weight:700">ACTIVE</span>'
        : '<span style="background:#f0f0f0;color:#666;padding:2px 8px;border-radius:8px;font-size:10px;font-weight:700">COMPLETED</span>';
      const wandb = /^https?:\/\//i.test(r.wandb_url||'')
        ? `<a href="${esc(r.wandb_url)}" target="_blank" style="color:var(--blue);text-decoration:none">W&amp;B ↗</a>`
        : '<span style="color:var(--dim)">—</span>';
      // Port chips (just the local-forwarded number) — no link, since
      // the dedicated OSMO column carries the deep-link.
      const ports = (r.servers || []).map(s => `:${s.local_port || '?'}`).join(', ');
      // OSMO deep-links per server. De-dup since multi-pod runs often
      // share the same workflow when each task_name maps separately.
      const seen = new Set();
      const osmoLinks = (r.servers || [])
        .filter(s => s.osmo_url && !seen.has(s.osmo_url) && seen.add(s.osmo_url))
        .map((s, i) => `<a href="${esc(s.osmo_url)}" target="_blank" style="color:var(--blue);text-decoration:none;font-weight:600">OSMO :${s.local_port} ↗</a>`)
        .join('<br>');
      const gpus = (r.learner_gpus || []).join(', ') || '<span style="color:var(--dim)">—</span>';
      return `<tr style="border-bottom:1px solid var(--border)">
        <td style="padding:8px 10px;font-weight:700;font-size:12px;word-break:break-all">${r.run_name}</td>
        <td style="padding:8px 10px;font-size:11px;color:var(--dim)" title="${fmtTime(r.mtime)}">${fmtDur(r.mtime)}</td>
        <td style="padding:8px 10px">${statusTag}</td>
        <td style="padding:8px 10px;font-size:11px">${gpus}</td>
        <td style="padding:8px 10px;font-size:11px">${ports || '<span style="color:var(--dim)">—</span>'}</td>
        <td style="padding:8px 10px;font-size:11px">${osmoLinks || '<span style="color:var(--dim)">—</span>'}</td>
        <td style="padding:8px 10px;font-size:11px">${wandb}</td>
      </tr>`;
    }).join('');
    el.innerHTML = `<table style="width:100%;background:var(--card);border:1px solid var(--border);border-radius:10px;border-collapse:collapse;box-shadow:0 1px 3px rgba(0,0,0,.04)">
      <thead><tr style="background:#fafbfa;border-bottom:1px solid var(--border)">
        <th style="text-align:left;padding:10px;font-size:10px;color:var(--dim);text-transform:uppercase;letter-spacing:.8px">Run</th>
        <th style="text-align:left;padding:10px;font-size:10px;color:var(--dim);text-transform:uppercase;letter-spacing:.8px">Last activity</th>
        <th style="text-align:left;padding:10px;font-size:10px;color:var(--dim);text-transform:uppercase;letter-spacing:.8px">Status</th>
        <th style="text-align:left;padding:10px;font-size:10px;color:var(--dim);text-transform:uppercase;letter-spacing:.8px">Learner GPUs</th>
        <th style="text-align:left;padding:10px;font-size:10px;color:var(--dim);text-transform:uppercase;letter-spacing:.8px">Local ports</th>
        <th style="text-align:left;padding:10px;font-size:10px;color:var(--dim);text-transform:uppercase;letter-spacing:.8px">OSMO</th>
        <th style="text-align:left;padding:10px;font-size:10px;color:var(--dim);text-transform:uppercase;letter-spacing:.8px">W&amp;B</th>
      </tr></thead>
      <tbody>${rows}</tbody></table>`;
  }).catch(e => {
    el.innerHTML = '<div class="empty-state" style="padding:20px;color:var(--red)">Error: '+e+'</div>';
  });
}

function renderAgentNotes(d){
  const sec=document.getElementById('agent-sec');
  if(!d||!d._present){sec.style.display='none';return}
  sec.style.display='';
  document.getElementById('agent-board').textContent=d.board||'(no board snapshot yet)';
  document.getElementById('agent-recap').textContent=d.recap||'';
  const ts=d.ts?d.ts.replace('T',' ').replace('Z',' UTC'):'';
  const nx=d.next_check_at?(' · next '+d.next_check_at.replace('T',' ').replace('Z','')):'';
  document.getElementById('agent-ts').textContent=(d.tick?('tick '+d.tick+' · '):'')+ts+nx;
  const acts=(d.actions||[]).slice().reverse();
  if(!acts.length){
    document.getElementById('agent-actions').innerHTML='<div style="color:var(--dim);text-align:center;padding:12px">No actions logged.</div>';
    return
  }
  document.getElementById('agent-actions').innerHTML=acts.map(a=>{
    const r=(a.result||'').toLowerCase();
    const col=r==='ok'?'var(--nv)':(r==='fail'||r==='err'||r==='error')?'var(--red)':'var(--dim)';
    const grp=a.group?'<span style="color:var(--blue);font-weight:600;margin-right:6px">['+a.group+']</span>':'';
    const t=a.ts?(a.ts.slice(5,10)+' '+a.ts.split('T')[1].slice(0,8)):'';
    return '<div style="border-bottom:1px solid var(--border);padding:4px 0;display:flex;gap:6px;align-items:flex-start">'
      +'<span style="color:var(--dim);font-family:monospace;flex-shrink:0">'+t+'</span>'
      +'<span style="color:'+col+';font-weight:700;flex-shrink:0">●</span>'
      +'<span style="font-family:monospace;word-break:break-all">'+grp+(a.cmd||'')+'</span></div>';
  }).join('');
}
// ─────────────────────── Evaluation ───────────────────────
function evHeadline(ev){
  // Headline = success rate when the run declares a success key, else mean return.
  const L=ev&&ev.latest||{};
  if(ev&&ev.success_key)return {label:'Success',value:L.success_rate,fmt:v=>(v*100).toFixed(1)+'%',key:'success_rate'};
  return {label:'Return',value:L.ep_rew_mean,fmt:v=>parseFloat(v).toFixed(1),key:'ep_rew_mean'};
}
function sparkline(hist,key){
  const pts=(hist||[]).filter(h=>h.status!=='error'&&h[key]!=null);
  if(pts.length<2)return '';
  const W=400,H=46,P=4,vals=pts.map(h=>h[key]);
  const lo=Math.min.apply(null,vals),hi=Math.max.apply(null,vals),span=(hi-lo)||1;
  const x=i=>P+i*(W-2*P)/(pts.length-1),y=v=>H-P-(v-lo)*(H-2*P)/span;
  const d=vals.map((v,i)=>(i?'L':'M')+x(i).toFixed(1)+' '+y(v).toFixed(1)).join(' ');
  const last=vals.length-1;
  return '<svg class="spark" viewBox="0 0 '+W+' '+H+'" preserveAspectRatio="none"><path d="'+d+'"/>'+
    '<circle cx="'+x(last).toFixed(1)+'" cy="'+y(vals[last]).toFixed(1)+'" r="3"/></svg>';
}
function clipUrl(srv,run,file){return '/api/eval_clip?server='+encodeURIComponent(srv)+'&run='+encodeURIComponent(run)+'&file='+encodeURIComponent(file)}
function clipsHtml(srv,run,clips){
  if(!clips||!clips.length)return '';
  return '<div class="clips">'+clips.map(c=>'<div class="clip"><video src="'+clipUrl(srv,run,c)+'" controls muted loop preload="metadata"></video>'+
    '<div class="clip-l" title="'+c+'">'+c+'</div></div>').join('')+'</div>';
}
function fmtAgo(ts){if(!ts)return '';const s=Math.max(0,Date.now()/1000-ts);
  return s<90?Math.round(s)+'s ago':s<5400?Math.round(s/60)+'m ago':Math.round(s/3600)+'h ago'}
function renderPreview(j){
  // Job-card section: latest evaluation of this run, from /server/state's job.evaluation.
  const ev=j.evaluation;
  if(!ev||!ev.latest)return '<div class="job-section-placeholder">No evaluation yet.<br>'+
    'Set <code>evaluation:</code> in the experiment config for scheduled evaluations, or click ▶ Evaluate now.</div>';
  const L=ev.latest,h=evHeadline(ev),run=j.run_name||j.experiment_name;
  const head='<div class="preview-head">'+
    '<span>'+h.label+'<b style="color:var(--purple)">'+(h.value!=null?h.fmt(h.value):'—')+'</b></span>'+
    '<span>Iteration<b>'+(L.iteration!=null?fmt(L.iteration):'—')+'</b></span>'+
    '<span>Episodes<b>'+(L.num_episodes||0)+'</b></span>'+
    '<span>Evaluations<b>'+ev.count+'</b></span>'+
    '<span>Last<b>'+fmtAgo(L.timestamp)+'</b></span></div>';
  const err=L.status==='error'?'<div class="ev-err">'+(L.error||'evaluation failed')+'</div>':'';
  return head+sparkline(ev.history,h.key)+err+clipsHtml(j._srv,run,(ev.clips||[]).slice(0,2));
}
function renderEvaluations(d){
  const el=document.getElementById('eval-grid');
  if(d.error)throw new Error(d.error);
  const rows=d.runs||[];
  document.getElementById('nav-eval').textContent=rows.length||'·';
  document.getElementById('eval-meta').textContent=rows.length?('· '+rows.length+' run'+(rows.length>1?'s':'')+(d.cached_age_s?' · cached '+d.cached_age_s+'s':'')):'';
  if(!rows.length){el.innerHTML='<div class="empty">No evaluations recorded yet.<br><br>'+
    'Scheduled: add <code>evaluation=EvaluationConfig(every_checkpoints=1, num_episodes=64, video_source="visualizer:kit")</code> to the experiment.<br>'+
    'On demand: <code>dex_scale eval run --experiment_name NAME</code> or ▶ Evaluate now on a job card.</div>';return}
  el.innerHTML='';
  rows.forEach(r=>{
    const ev=r.evaluation,L=ev.latest||{},h=evHeadline(ev);
    const card=document.createElement('div');card.className='ev'+(r.active?' active':'');
    const info=Object.entries(L.info_means||{}).filter(([k])=>k!==ev.success_key).slice(0,6)
      .map(([k,v])=>'<span class="jtag">'+k+': <b>'+(typeof v==='number'?v.toFixed(3):v)+'</b></span>').join('');
    card.innerHTML=
      '<div class="ev-hdr"><div><div class="ev-name">'+(r.experiment_name||r.run_name)+'</div>'+
        '<div class="ev-sub">'+r.run_name+(L.task?' · '+L.task:'')+'</div></div>'+
        '<div class="job-badge" style="'+(r.active?'':'background:#f0e8ff;color:var(--purple);border-color:rgba(112,64,176,.2)')+'">'+(r.active?'● Training':'■ Finished')+'</div></div>'+
      '<div class="ev-metrics">'+
        '<div class="jm"><div class="jm-v sr">'+(h.value!=null?h.fmt(h.value):'—')+'</div><div class="jm-l">'+h.label+'</div></div>'+
        '<div class="jm"><div class="jm-v rew">'+(L.ep_rew_mean!=null?parseFloat(L.ep_rew_mean).toFixed(1):'—')+'</div><div class="jm-l">Return</div></div>'+
        '<div class="jm"><div class="jm-v it">'+(L.iteration!=null?fmt(L.iteration):'—')+'</div><div class="jm-l">Iteration</div></div>'+
        '<div class="jm"><div class="jm-v env">'+(L.num_episodes||0)+'</div><div class="jm-l">Episodes</div></div>'+
      '</div>'+
      sparkline(ev.history,h.key)+
      '<div class="job-tags">'+
        '<span class="jtag">Evaluations: <b>'+ev.count+'</b></span>'+
        '<span class="jtag">Envs: <b>'+(L.num_envs||'—')+'</b></span>'+
        '<span class="jtag">Wall: <b>'+(L.elapsed_s!=null?L.elapsed_s.toFixed(0)+'s':'—')+'</b></span>'+
        '<span class="jtag">Last: <b>'+fmtAgo(L.timestamp)+'</b></span>'+
        (L.wandb_logged?'<span class="jtag" style="border-color:var(--yellow)">📊 <b style="color:var(--yellow)">in W&B</b></span>':'')+
        (/^https?:\/\//i.test(r.wandb_url||'')?'<a href="'+esc(r.wandb_url)+'" target="_blank" class="jtag" style="text-decoration:none;border-color:var(--yellow)">↗ <b style="color:var(--yellow)">W&B run</b></a>':'')+
        info+'</div>'+
      (L.status==='error'?'<div class="ev-err">'+(L.error||'evaluation failed')+'</div>':'')+
      clipsHtml(r.servers[0]&&r.servers[0].server,r.run_name,ev.clips)+
      '<div class="ev-foot">'+
        (r.active?'<button class="add-btn" style="margin-top:0;color:var(--purple)" onclick="openE(\''+(r.experiment_name||r.run_name)+'\',\''+(r.servers[0]&&r.servers[0].server||'')+'\')">▶ Evaluate now</button>'+
          '<button class="add-btn" style="margin-top:0" onclick="recordClip(this,\''+(r.experiment_name||r.run_name)+'\',\''+(r.servers[0]&&r.servers[0].server||'')+'\')">● Record clip</button>':'')+
        (ev.latest_clip?'<span class="jtag">Last clip: <b>v'+(ev.latest_clip.policy_version!=null?ev.latest_clip.policy_version:'?')+'</b> '+fmtAgo(ev.latest_clip.timestamp)+'</span>':'')+
        '<span class="jtag">Server'+(r.servers.length>1?'s':'')+': <b>'+r.servers.map(x=>x.server).join(', ')+'</b></span>'+
        (L.checkpoint?'<span class="jtag" title="'+L.checkpoint+'">ckpt: <b>'+L.checkpoint.split('/').pop()+'</b></span>':'')+
      '</div>';
    el.appendChild(card);
  });
}
// ─────────────────────── Server controls ───────────────────────
function _srvAction(btn,url,body,done){
  const old=btn.textContent;btn.disabled=true;btn.textContent='…';
  fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
    .then(r=>r.json()).then(d=>{btn.textContent=d.status==='success'?'✓':'✗';btn.title=d.message||'';if(d.status!=='success')alert(d.message||JSON.stringify(d));done&&done(d)})
    .catch(e=>{btn.textContent='✗';alert(String(e))})
    .finally(()=>setTimeout(()=>{btn.textContent=old;btn.disabled=false;if(typeof poll==='function')poll()},4000));
}
function restartPool(server,btn){
  if(!confirm('Restart the worker pool on '+server+'?\n\nEvery running script on it is killed and all workers respawn.'))return;
  _srvAction(btn,'/api/server/restart_pool',{server});
}
function killServer(server,btn){
  const wf=(window._srvWf||{})[server];
  let msg;
  if(wf){
    const siblings=Object.entries(window._srvWf||{}).filter(([s,w])=>w===wf&&s!==server).map(([s])=>s);
    msg='Cancel OSMO workflow '+wf+'?\n\nThis kills server '+server+(siblings.length?' AND its siblings in the same workflow: '+siblings.join(', '):'')+'.\nEvery experiment on them dies. The pods are released.';
  }else msg='Stop local server '+server+'?\n\nIts worker pool is torn down and the serve process exits.';
  if(!confirm(msg))return;
  _srvAction(btn,'/api/server/kill',{server});
}
function consolidateServers(btn){
  const msg=document.getElementById('consolidate-msg');btn.disabled=true;msg.textContent='reconciling the OSMO registry and tunnels…';
  fetch('/api/osmo/consolidate',{method:'POST'}).then(r=>r.json()).then(d=>{
    const s=d.summary||{};
    msg.textContent=(d.ok?'✓ ':'✗ ')+'pruned '+(s.pruned||0)+' · fixed '+(s.fixed||0)+' · added '+(s.added||0)+' · restarted '+(s.restarted||0)+
      (d.message?' · '+d.message:'')+(d.discovery===false?' · this dashboard was started with --servers; restart it without the flag to follow the registry':'');
    if(!d.ok&&d.steps){const f=d.steps.find(x=>x.failed);if(f)alert(f.name+' failed (rc '+f.rc+'):\n'+f.output.slice(-1500))}
    if(typeof poll==='function')poll();
  }).catch(e=>{msg.textContent='✗ '+e}).finally(()=>{btn.disabled=false});
}
// ─────────────────────── Tasks ───────────────────────
window._tasks=null;
function loadTasks(fresh){
  fetch('/api/tasks'+(fresh?'?fresh=1':'')).then(r=>r.json()).then(d=>{window._tasks=d;renderTasks(d)})
    .catch(e=>{document.getElementById('tasks-tbl').innerHTML='<div class="empty">Error: '+e+'</div>'});
}
function esc(x){return String(x==null?'':x).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/"/g,'&quot;')}
function bestMetric(p){const m=p.metrics||{};const keys=Object.keys(m).filter(k=>k.startsWith('Best/'));if(!keys.length)return '';
  const best=keys.map(k=>[k.slice(5),m[k]]).sort((a,b)=>b[1]-a[1])[0];return best[0]+' '+Number(best[1]).toFixed(2)}
function renderTasks(d){
  const el=document.getElementById('tasks-tbl');if(!d){return}
  if(d.error)throw new Error(d.error);
  const q=(document.getElementById('tasks-filter').value||'').toLowerCase();
  const rows=(d.tasks||[]).filter(t=>!q||JSON.stringify(t).toLowerCase().includes(q));
  document.getElementById('nav-tasks').textContent=(d.tasks||[]).length||'·';
  document.getElementById('tasks-meta').textContent='· '+(d.tasks||[]).length+' tasks · '+(d.experiment_count||0)+' experiment configs'+(d.cached_age_s?' · cached '+d.cached_age_s+'s':'');
  if(!rows.length){el.innerHTML='<div class="empty">No tasks known. Tasks come from experiments/configs/*.py, the Policy Library, workflow registration scripts and run history.</div>';return}
  let h='<table class="tasks"><thead><tr><th>Task</th><th>Registered by</th><th>Experiments</th><th>Policies</th><th>Runs</th><th>Latest eval</th></tr></thead><tbody>';
  rows.forEach(t=>{
    const reg=(t.registered_by||[]).map(x=>'<div class="chip"><span class="meta" title="'+esc(x)+'">'+esc(x.split('/').pop())+'</span></div>').join('')||'<span style="color:var(--dim)">core / unknown</span>';
    const exps=(t.experiments||[]).map(e=>e.error
      ?'<div class="chip err" title="'+esc(e.error)+'">'+esc(e.path.split('/').pop())+' ✗</div>'
      :'<div class="chip"><span title="'+esc(e.path)+'">'+esc(e.name)+'</span><span class="meta">'+esc(e.learner)+' / '+esc(e.rollout)+' · '+e.nodes+'n · '+fmt(e.total_envs)+' envs'+(e.evaluation?' · eval':'')+'</span>'+
        '<span class="act" data-launch="'+esc(e.path)+'">🚀 Launch</span></div>').join('')||'<span style="color:var(--dim)">—</span>';
    const pols=(t.policies||[]).map(p=>'<div class="chip"><span title="'+esc(p.checkpoint)+'">'+esc(p.name)+'</span>'+(bestMetric(p)?'<span class="meta">'+esc(bestMetric(p))+'</span>':'')+
        (/^https?:\/\//i.test(p.wandb_url||'')?'<a class="meta" href="'+esc(p.wandb_url)+'" target="_blank">↗</a>':'')+
        '<span class="act purple" data-checkpoint="'+esc(p.checkpoint)+'" data-task="'+esc(t.task)+'" data-setup="'+esc((t.registered_by||[]).join(' '))+'">▶ Play</span></div>').join('')||'<span style="color:var(--dim)">—</span>';
    const r=t.runs||{};
    const runs=(r.total?('<b>'+r.total+'</b> run'+(r.total>1?'s':'')+(r.active?' · <b style="color:var(--nv)">'+r.active+' live</b>':'')+
      (r.last_mtime?'<br><span style="color:var(--dim)">last '+fmtAgo(r.last_mtime)+'</span>':'')+
      (r.recent||[]).slice(0,3).map(x=>'<br><span class="meta" style="font-family:monospace;font-size:10px">'+esc(x.run_name)+(/^https?:\/\//i.test(x.wandb_url||'')?' <a href="'+esc(x.wandb_url)+'" target="_blank">📊</a>':'')+'</span>').join('')):'<span style="color:var(--dim)">—</span>');
    const ev=t.latest_eval;
    const evh=ev?((ev.success_rate!=null?'<b style="color:var(--purple)">'+(ev.success_rate*100).toFixed(1)+'%</b> success':(ev.ep_rew_mean!=null?'<b>'+Number(ev.ep_rew_mean).toFixed(1)+'</b> return':'—'))+
      '<br><span style="color:var(--dim)">'+esc(ev.run_name)+' · iter '+(ev.iteration!=null?ev.iteration:'?')+' · '+fmtAgo(ev.timestamp)+'</span>'):'<span style="color:var(--dim)">—</span>';
    h+='<tr><td class="tname">'+esc(t.task)+'</td><td>'+reg+'</td><td>'+exps+'</td><td>'+pols+'</td><td>'+runs+'</td><td>'+evh+'</td></tr>';
  });
  el.innerHTML=h+'</tbody></table>';
  el.querySelectorAll('[data-launch]').forEach(button=>button.addEventListener('click',()=>openL(button.dataset.launch)));
  el.querySelectorAll('[data-checkpoint]').forEach(button=>button.addEventListener('click',()=>
    playFromLibrary(button.dataset.checkpoint,button.dataset.task,button.dataset.setup)));
}
function playFromLibrary(ckpt,task,setup){
  document.getElementById('pl-lib').value='';
  plInit();
  document.getElementById('pl-ckpt').value=ckpt;document.getElementById('pl-task').value=task;
  document.getElementById('pl-video').value='';
  document.getElementById('pl-env').value='';
  document.getElementById('pl-setup').value=setup||'';
  document.getElementById('nav-tab-evaluation').click();
  window.scrollTo({top:0,behavior:'smooth'});
}
function openL(cfg){
  document.getElementById('lm-cfg').value=cfg;document.getElementById('lm-r').className='modal-r';
  const box=document.getElementById('lm-servers');box.innerHTML='';
  (window._servers||[]).forEach((s,i)=>{box.innerHTML+='<label><input type="checkbox" value="'+esc(s)+'" '+(i===0?'checked':'')+'> '+esc(s)+'</label>'});
  if(!(window._servers||[]).length)box.innerHTML='<span style="color:var(--dim)">no servers configured; launch needs --servers</span>';
  document.getElementById('lModal').classList.add('open');
}
function closeL(){document.getElementById('lModal').classList.remove('open')}
function submitL(){
  const servers=[...document.querySelectorAll('#lm-servers input:checked')].map(x=>x.value);
  const sets=document.getElementById('lm-set').value.split('\n').map(x=>x.trim()).filter(Boolean);
  const body={config:document.getElementById('lm-cfg').value,servers,set:sets,rollout_stage:document.getElementById('lm-reuse').checked?'reuse':null};
  const r=document.getElementById('lm-r');r.className='modal-r';r.textContent='launching…';r.style.display='block';
  fetch('/api/launch',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
    .then(x=>x.json()).then(d=>{
      if(d.status==='success'){r.className='modal-r ok';r.textContent='✓ '+d.message+' — follow it in the Jobs tab; log: '+d.log;setTimeout(()=>{closeL();switchTabTo('jobs')},2500)}
      else{r.className='modal-r err';r.textContent='✗ '+(d.message||JSON.stringify(d))}
    }).catch(e=>{r.className='modal-r err';r.textContent='✗ '+e});
}
function switchTabTo(id){const nav=[...document.querySelectorAll('.nav-tab')].find(n=>n.getAttribute('onclick').includes("'"+id+"'"));if(nav)nav.click()}
// ─────────────────────── Policy player (recorder worker + rerun) ───────────────────────
let _plLibrary=[];
function plInit(){
  if(window._plInit)return;window._plInit=true;
  // Restore defaults before a task selection, and never overwrite edits on a config retry.
  if(!window._plSettingsRestored){
    const setup=localStorage.getItem('dex.pl-setup');
    if(setup)document.getElementById('pl-setup').value=setup;
    window._plSettingsRestored=true;
  }
  const bound=document.getElementById('pl-bound');
  fetch('/api/config').then(r=>r.json()).then(c=>{
    if(c.error)throw new Error(c.error);
    window._plRecorder=c.recorder||null;
    if(c.recorder){bound.style.color='';bound.innerHTML='<b>'+c.recorder+'</b> <span style="color:var(--dim)">(the worker this dashboard was started with)</span>';loadRecorder()}
    else{bound.textContent='none — start the dashboard with --recorder HOST:PORT';
      document.getElementById('pl-live').innerHTML='<div class="job-section-placeholder">This dashboard was started without <code>--recorder HOST:PORT</code>.<br>The Policy Player drives only that worker.</div>'}
    fetch('/api/policies').then(r=>r.json()).then(d=>{
      _plLibrary=d.policies||[];const lib=document.getElementById('pl-lib');
      _plLibrary.forEach((p,i)=>{if(!p.checkpoint)return;const o=document.createElement('option');o.value=i;o.textContent=(p.task||'?')+' · '+(p.name||p.checkpoint);lib.appendChild(o)});
    }).catch(()=>{});
  }).catch(e=>{window._plInit=false;bound.textContent='config unavailable: '+e.message});
}
function plPickLibrary(){
  const i=document.getElementById('pl-lib').value;if(i==='')return;const p=_plLibrary[parseInt(i)];
  document.getElementById('pl-ckpt').value=p.checkpoint||'';document.getElementById('pl-task').value=p.task||'';
  document.getElementById('pl-video').value='';
  document.getElementById('pl-env').value='';  // overrides belong to a task; a new pick starts clean
  document.getElementById('pl-setup').value=(p.setup_scripts||[]).join(' ');
}
function renderRecorder(d){
  const st=document.getElementById('pl-status'),live=document.getElementById('pl-live');
  const recs=(d&&d.recorders)||[];
  if(!recs.length){st.innerHTML='';live.innerHTML='<div class="job-section-placeholder">No recorder worker answered.<br>Start the pool with <code>dex_scale serve --gpus ... --recorder GPU:IDX</code>.</div>';return}
  const r=recs[0];
  st.innerHTML='<span>Recorder<b>'+(r.worker_url?r.worker_url:(r.gpu+':'+r.worker_index))+' · pid '+r.pid+'</b></span>'+
    '<span>State<b style="color:'+(r.is_busy?'var(--nv)':'var(--dim)')+'">'+(r.is_busy?'playing':'idle')+'</b></span>'+
    '<span>Visualizer<b>'+(r.visualizer||'—')+'</b></span>'+
    (r.currently_executing?'<span>Script<b>'+r.currently_executing.split('/').pop()+'</b></span>':'')+
    (r.viewer_url?'<span>Viewer<b><a href="'+r.viewer_url+'" target="_blank" style="color:var(--blue)">open ↗</a></b></span>':'');
  const errBox=document.getElementById('pl-err');
  if(!r.is_busy&&r.last_failure&&r.last_failure.error){
    const f=r.last_failure;
    errBox.style.display='';errBox.innerHTML='<b>Last play failed</b> ('+(f.script||'')+' · '+fmtAgo(f.at)+')<br>'+
      '<span style="font-family:monospace;word-break:break-all">'+f.error.replace(/</g,'&lt;')+'</span>'+
      (f.tail?'<details style="margin-top:4px"><summary style="cursor:pointer">traceback</summary><pre style="white-space:pre-wrap;font-size:10px;margin:4px 0 0">'+f.tail.replace(/</g,'&lt;')+'</pre></details>':'');
  }else errBox.style.display='none';
  if(r.viewer_url&&r.viewer_ready!==false){
    const cur=live.querySelector('iframe');
    if(!cur||cur.getAttribute('src')!==r.viewer_url)live.innerHTML='<iframe src="'+r.viewer_url+'" allow="fullscreen"></iframe>';
  }else if(r.viewer_url){
    if(!live.querySelector('.pl-waiting'))live.innerHTML='<div class="job-section-placeholder pl-waiting">Viewer is not reachable yet.<br>Press ▶ Play to start it. For a remote worker, forward both Rerun ports (web and gRPC) and pass the forwarded URL with <code>--viewer</code>.</div>';
  }else live.innerHTML='<div class="job-section-placeholder">Recorder has no rerun visualizer; start it with <code>--recorder GPU:IDX:rerun</code>.</div>';
}
function loadRecorder(){
  if(!window._plRecorder)return;
  fetch('/api/recorder').then(r=>r.json()).then(renderRecorder).catch(()=>{});
}
function plPlay(){
  const v=id=>document.getElementById(id).value.trim();
  ['pl-setup'].forEach(id=>localStorage.setItem('dex.'+id,v(id)));
  const body={checkpoint:v('pl-ckpt'),task:v('pl-task'),num_envs:parseInt(v('pl-envs')||'4'),
    num_episodes:parseInt(v('pl-eps')||'0'),max_steps:parseInt(v('pl-steps')||'0'),viewer_stride:parseInt(v('pl-stride')||'3'),
    reuse_sim:document.getElementById('pl-reuse').checked,replay_revision:document.getElementById('pl-replay').checked,
    setup_scripts:v('pl-setup'),env_overrides:v('pl-env')};
  if(v('pl-video'))body.video_source=v('pl-video');
  const msg=document.getElementById('pl-msg');msg.textContent='submitting…';
  fetch('/api/recorder/play',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
    .then(r=>r.json()).then(d=>{msg.textContent=d.status==='success'?'▶ '+d.message:'✗ '+(d.message||d.error||JSON.stringify(d));setTimeout(loadRecorder,2000)})
    .catch(e=>{msg.textContent='✗ '+e});
}
function plStop(){
  const msg=document.getElementById('pl-msg');msg.textContent='stopping…';
  fetch('/api/recorder/stop',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'})
    .then(r=>r.json()).then(d=>{msg.textContent=d.status==='success'?'■ stopped':'✗ '+(d.message||JSON.stringify(d));setTimeout(loadRecorder,2000)})
    .catch(e=>{msg.textContent='✗ '+e});
}
setInterval(()=>{if(document.getElementById('tab-evaluation').classList.contains('active'))loadRecorder()},5000);
function loadEvaluations(fresh){
  plInit();
  fetch('/api/evaluations'+(fresh?'?fresh=1':'')).then(r=>r.json()).then(renderEvaluations)
    .catch(e=>{document.getElementById('eval-grid').innerHTML='<div class="empty">Error: '+e+'</div>'});
}
function recordClip(btn,exp,srv){
  btn.disabled=true;const old=btn.textContent;btn.textContent='● requesting…';
  fetch('/api/record_clip',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({server:srv,experiment_name:exp})})
    .then(r=>r.json()).then(d=>{btn.textContent=d.status==='success'?'● requested':'✗ '+(d.message||'failed');setTimeout(()=>{btn.textContent=old;btn.disabled=false},4000)})
    .catch(e=>{btn.textContent='✗ '+e;setTimeout(()=>{btn.textContent=old;btn.disabled=false},4000)});
}
function openE(exp,srv){
  document.getElementById('em-exp').value=exp;document.getElementById('em-srv').value=srv;
  document.getElementById('em-r').className='modal-r';document.getElementById('eModal').classList.add('open');
}
function closeE(){document.getElementById('eModal').classList.remove('open')}
function submitE(){
  const v=id=>document.getElementById(id).value.trim();
  const body={server:v('em-srv'),experiment_name:v('em-exp')};
  if(v('em-eps'))body.num_episodes=parseInt(v('em-eps'));
  if(v('em-envs'))body.num_envs=parseInt(v('em-envs'));
  if(v('em-video'))body.video_source=v('em-video');
  if(v('em-key'))body.success_key=v('em-key');
  if(v('em-gpu'))body.gpu=v('em-gpu');
  const r=document.getElementById('em-r');r.className='modal-r';r.textContent='Submitting…';r.style.display='block';
  fetch('/api/run_eval',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
    .then(x=>x.json()).then(d=>{
      if(d.status==='success'){r.className='modal-r ok';r.textContent='✓ '+(d.message||'submitted')+' — results appear when the worker finishes';setTimeout(()=>{closeE();loadEvaluations(true)},1500)}
      else{r.className='modal-r err';r.textContent='✗ '+(d.message||d.error||JSON.stringify(d))}
    }).catch(e=>{r.className='modal-r err';r.textContent='✗ '+e});
}
function pollAgent(){fetch('/api/agent_notes').then(r=>r.json()).then(renderAgentNotes).catch(()=>{})}
// A status poll can take up to the per-server timeout; never stack a second one on top of it.
let statusPollInflight=false;
function poll(){pollAgent();if(statusPollInflight)return;statusPollInflight=true;fetch('/api/cluster_status').then(r=>r.json()).then(render).catch(e=>{
  document.getElementById('ts').textContent='Error: '+e}).finally(()=>{statusPollInflight=false})}
poll();setInterval(poll,5000);
</script>
</body></html>
"""


_STATUS_TIMEOUT_S = 20.0


def _load_osmo_port_to_workflow() -> dict:
    """Map ``local_port`` → ``(workflow_name, task_name)`` from
    ``osmo_dex_servers.json``.

    Returns an empty dict if the file is absent (local-only test setup
    that doesn't go through OSMO). ``task_name`` may be ``None`` for
    single-server workflows that pre-date the multi-task layout — the
    URL builder then falls back to the workflow-overview page.
    """
    from dex_scale.cluster.helpers import osmo_config_path

    path = osmo_config_path()
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text())
        return {
            int(server["local_port"]): (server["workflow_name"], server.get("task_name"))
            for server in data.get("dex_servers", [])
            if server.get("local_port") and server.get("workflow_name")
        }
    except (OSError, ValueError, KeyError):
        return {}


_REPO_ROOT = Path(__file__).resolve().parents[4]

# Standalone script names a secondary node runs for a multi-node job: the learner rank
# proxies ``<run>_learner-<node>-<rank>`` and legacy ``<run>_rank<N>``. Only rank 0's node
# has the orchestrator record, so these must fold into the run, not pose as jobs.
_SCRIPT_RANK_SUFFIX = re.compile(r"^(?P<run>.+?)(?:_learner-\d+-\d+|_learner\d+|_rank\d+)$")


def script_runs(script_names: list[str]) -> list[dict]:
    """Group a server's running standalone scripts by the run they belong to."""
    grouped: dict[str, int] = {}
    for name in script_names:
        match = _SCRIPT_RANK_SUFFIX.match(name)
        run = match.group("run") if match else name
        grouped[run] = grouped.get(run, 0) + 1
    return [{"run_name": run, "scripts": count} for run, count in grouped.items()]


def cancel_osmo_workflow(workflow: str, *, timeout: float = 180.0) -> str:
    """``osmo workflow cancel`` from the dashboard host; the workflow's pods are released."""
    import shutil
    import subprocess

    if shutil.which("osmo") is None:
        raise RuntimeError(
            "the osmo CLI is not on this dashboard host's PATH; cancel the workflow from a machine that has it"
        )
    proc = subprocess.run(
        ["osmo", "workflow", "cancel", workflow, "--message", "killed from the dex_scale dashboard"],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"osmo workflow cancel {workflow} failed: {(proc.stderr or proc.stdout).strip()[:400]}")
    return proc.stdout.strip()


def load_experiment_summary(path: Path, root: Path) -> dict:
    """Import one experiment config in isolation; a broken file is reported, not fatal."""

    rel = str(path.relative_to(root))
    try:
        spec = importlib.util.spec_from_file_location(f"dex_dashboard_cfg_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cfg = getattr(module, "config", None)
        if cfg is None:
            return {"path": rel, "error": "module defines no `config`"}
        nodes = cfg.per_node if isinstance(cfg.per_node, list) else [cfg.per_node]
        return {
            "path": rel,
            "name": cfg.name,
            "tasks": list(cfg.tasks),
            "learner": cfg.learner,
            "rollout": cfg.rollout,
            "nodes": len(nodes),
            "envs_per_rollout": nodes[0].envs_per_rollout if nodes else None,
            "total_envs": sum(n.total_envs for n in nodes),
            "rollout_gpus": [g for n in nodes for g in n.rollout_gpus],
            "learner_gpus": [g for n in nodes for g in n.learner_gpus],
            "setup_scripts": list(cfg.rollout_setup_scripts),
            "evaluation": cfg.evaluation is not None,
        }
    except (Exception, SystemExit) as e:  # a config's own validation may sys.exit; report it like any error
        return {"path": rel, "error": f"{type(e).__name__}: {e}"[:300]}


def create_web_dashboard_app(
    servers: list[str],
    *,
    host: str = "127.0.0.1",
    discover: Callable[[], list[str]] | None = None,
    recorder: str | None = None,
    viewer_url: str | None = None,
    repo_root: Path | None = None,
) -> Flask:
    """Build the dashboard app.

    Args:
        servers: Fixed server list, used when ``discover`` is ``None``.
        host: Listener address. Requests may name this address or a loopback host;
            wildcard binds do not trust arbitrary hostnames.
        discover: Re-resolves the server list on every status poll so a fleet
            relaunch (new OSMO registry rows) shows up without restarting the
            dashboard. The OSMO port map is re-read alongside it.
        recorder: One recorder worker's own HTTP endpoint (``host:port``); the
            Policy Player then drives it directly, with no DexScaleServer in the loop.
        viewer_url: Overrides the rerun viewer URL derived from that worker.
        repo_root: Checkout whose ``experiments/configs`` and ``scripts/workflows``
            the Tasks tab reads; defaults to this installation's.
    """
    app = Flask("dex_dashboard")
    trusted_hosts = {"localhost", "127.0.0.1", "::1"}
    if host not in {"0.0.0.0", "::"}:
        trusted_hosts.add(host.lower())

    @app.before_request
    def check_control_origin() -> tuple[Response, int] | None:
        # A matching Origin alone does not stop a hostname rebinding to loopback.
        target = urlsplit(request.host_url)
        if target.hostname not in trusted_hosts:
            return jsonify({"status": "error", "message": "Untrusted dashboard host."}), 403
        if request.method in {"GET", "HEAD", "OPTIONS"}:
            return None
        denied = ({"status": "error", "message": "Dashboard controls require a same-origin browser request."}, 403)
        if request.headers.get("Sec-Fetch-Site") in {"cross-site", "same-site"}:
            return jsonify(denied[0]), denied[1]
        origin = request.headers.get("Origin")
        if origin is None:
            return None  # CLI clients do not send browser origin headers.
        try:
            source = urlsplit(origin)
            ports = {"http": 80, "https": 443}
            source_port = source.port if source.port is not None else ports.get(source.scheme)
            target_port = target.port if target.port is not None else ports.get(target.scheme)
            source_address = (source.scheme, source.hostname, source_port)
            target_address = (target.scheme, target.hostname, target_port)
        except ValueError:
            return jsonify(denied[0]), denied[1]
        if source_address != target_address:
            return jsonify(denied[0]), denied[1]
        return None

    @app.route("/api/config")
    def api_config():
        return jsonify({"servers": _current_servers(), "recorder": recorder, "viewer_url": viewer_url})

    @app.route("/")
    def index():
        return render_template_string(_HTML)

    port_to_workflow = _load_osmo_port_to_workflow()
    # Keep one validated base for the dashboard lifetime, including later discoveries.
    osmo_url_base = os.environ.get("DEX_OSMO_URL_BASE")
    if osmo_url_base:
        parsed_base = urlsplit(osmo_url_base)
        if (
            parsed_base.scheme not in ("http", "https")
            or not parsed_base.hostname
            or "?" in osmo_url_base
            or "#" in osmo_url_base
        ):
            raise ValueError("DEX_OSMO_URL_BASE must be an HTTP(S) workflow base URL without a query or fragment")
        osmo_url_base = osmo_url_base.rstrip("/")

    @app.errorhandler(ServiceUnavailable)
    def configuration_error(error: ServiceUnavailable) -> tuple[Response, int]:
        return jsonify({"error": error.description}), 503

    def _osmo_entry_for(server_str: str) -> tuple[str | None, str | None]:
        """Return ``(workflow_name, task_name)`` for ``host:port``.

        Either may be ``None`` if the server isn't in the OSMO registry
        or pre-dates the multi-task layout.
        """
        if ":" not in server_str:
            return None, None
        host, port = server_str.rsplit(":", 1)
        host = host.lower()
        if host.startswith("[") and host.endswith("]"):
            host = host[1:-1]
        # Registry ports describe local forwards, not unrelated remote listeners.
        if host not in ("localhost", "127.0.0.1", "::1"):
            return None, None
        try:
            p = int(port)
        except ValueError:
            return None, None
        return port_to_workflow.get(p, (None, None))

    def _validate_osmo_links(current: list[str]) -> None:
        if osmo_url_base:
            return
        if any(_osmo_entry_for(server)[0] is not None for server in current):
            raise ValueError(
                "DEX_OSMO_URL_BASE is required for OSMO workflow links; "
                "set it to your workflow base URL and restart the dashboard"
            )

    _validate_osmo_links(servers if discover is None else discover())

    def _current_servers() -> list[str]:
        """Servers for this poll; discovery also refreshes the OSMO port map."""
        if discover is None:
            return servers
        port_to_workflow.clear()
        port_to_workflow.update(_load_osmo_port_to_workflow())
        current = discover()
        try:
            _validate_osmo_links(current)
        except ValueError as error:
            # Startup raises directly; later discoveries need a JSON HTTP error.
            raise ServiceUnavailable(description=str(error)) from error
        return current

    def _osmo_url_for(server_str: str) -> str | None:
        """Return the OSMO URL for ``host:port`` (or None).

        For multi-server workflows (``task_name`` present) deep-links
        straight to that task's logs:
            {base}/{workflow}?group=dex-servers&task={task}&retry=0&tab=logs
        For legacy single-server workflows (no ``task_name``) returns
        the workflow overview page.
        """
        wf, task = _osmo_entry_for(server_str)
        if not wf:
            return None
        if task:
            return f"{osmo_url_base}/{quote(wf, safe='')}?group=dex-servers&task={quote(task, safe='')}&retry=0&tab=logs"
        return f"{osmo_url_base}/{quote(wf, safe='')}"

    @app.route("/api/cluster_status")
    def api_status():
        results = []
        polled = _current_servers()
        if not polled:
            return jsonify({"servers": results})
        with ThreadPoolExecutor(max_workers=len(polled)) as pool:
            futures = {pool.submit(_q, s): s for s in polled}
            for f in futures:
                server, data = f.result()
                osmo_url = _osmo_url_for(server)
                wf_name, _ = _osmo_entry_for(server)
                if data is None:
                    results.append(
                        {
                            "server": server,
                            "data": None,
                            "jobs": [],
                            "scripts": [],
                            "deps": [],
                            "workers_total": 0,
                            "workers_available": 0,
                            "workers_detail": [],
                            "claims": {},
                            "claims_count": 0,
                            "workflow_name": wf_name,
                            "osmo_url": osmo_url,
                        }
                    )
                else:
                    jobs = data.get("active_jobs", [])
                    seen = set()
                    unique = []
                    claims = data.get("worker_claims", {})
                    for j in jobs:
                        key = j.get("run_name") or j.get("experiment_name") or j.get("name")
                        if key not in seen:
                            seen.add(key)
                            # Match claims by run_name or experiment_name prefix
                            exp = j.get("experiment_name", j.get("name", ""))
                            rn = j.get("run_name", "")
                            j["gpu_ids"] = [
                                g for g, jn in claims.items() if jn == rn or jn == exp or jn.startswith(exp)
                            ]
                            unique.append(j)
                    results.append(
                        {
                            "server": server,
                            "data": True,
                            "jobs": unique,
                            "scripts": data.get("running_scripts", []),
                            "script_runs": script_runs(data.get("running_scripts", [])),
                            "deps": data.get("deps", []),
                            "build": data.get("build", {}),
                            "workers_total": data.get("workers_total", 0),
                            "workers_available": data.get("workers_available", 0),
                            "workers_detail": data.get("workers_detail", []),
                            "claims": {str(k): v for k, v in claims.items()},
                            "claims_count": len(claims),
                            "workflow_name": wf_name,
                            "osmo_url": osmo_url,
                        }
                    )
        return jsonify({"servers": results})

    @app.route("/api/worker_detail")
    def api_worker_detail():
        # Worker ports only exist on the server's host, so the server proxies.
        server = request.args.get("server")
        wp = request.args.get("port")
        if not server or not wp:
            return jsonify({"error": "Missing server or port"}), 400
        try:
            return jsonify(DexScaleClient(server, timeout=10).worker_detail(int(wp)))
        except DexScaleClientError as e:
            return jsonify({"error": str(e)}), 502

    @app.route("/api/add_rollout", methods=["POST"])
    def api_add():

        d = request.get_json()
        exp, task, gpu = d.get("experiment_name"), d.get("task"), d.get("gpu")
        pta = d.get("per_task_args", [])
        if not all([exp, task, gpu]):
            return jsonify({"error": "Missing fields"}), 400
        cmd = [
            sys.executable,
            "-m",
            "dex_scale",
            "rollout",
            "add",
            "--experiment_name",
            exp,
            "--task",
            task,
            "--gpu",
            gpu,
        ]
        if pta:
            cmd.extend(["--per_task_args"] + pta)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return jsonify({"status": "success" if r.returncode == 0 else "error", "stdout": r.stdout, "stderr": r.stderr})

    @app.route("/api/remove_rollout", methods=["POST"])
    def api_remove():

        d = request.get_json()
        exp, gpu = d.get("experiment_name"), d.get("gpu")
        if not all([exp, gpu]):
            return jsonify({"error": "Missing fields"}), 400
        cmd = [sys.executable, "-m", "dex_scale", "rollout", "remove", "--experiment_name", exp, "--gpu", gpu]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return jsonify({"status": "success" if r.returncode == 0 else "error", "stdout": r.stdout, "stderr": r.stderr})

    # TTL cache for /api/history. The expensive path is fanning out to
    # every server, each scanning + parsing up to 50 orchestrator.json
    # files. orchestrator.json changes at most once per training iter
    # (mtime bump from _write_state_file) and the History view doesn't
    # need to be live to the second — a 30s TTL hides the scan cost.
    # Force-refresh via ``?fresh=1`` query param.
    _history_cache: dict = {"ts": 0.0, "payload": None}
    _HISTORY_TTL_S = 30.0

    @app.route("/api/history")
    def api_history():
        """Aggregate orchestrator.json entries across all servers.

        Each server returns its local ``logs/experiments/*/orchestrator.json``
        list via ``GET /server/orchestrator_history``. We group by
        ``run_name`` — when a multi-pod run wrote orchestrator.json on
        multiple pods, all of those servers are unioned into the same
        history row, decorated with the local-forwarded port and OSMO
        URL for each.

        Cached for ``_HISTORY_TTL_S`` seconds; pass ``?fresh=1`` to bypass.
        """

        # Cache hit path
        now = _time.time()
        if (
            request.args.get("fresh") != "1"
            and _history_cache["payload"] is not None
            and (now - _history_cache["ts"]) < _HISTORY_TTL_S
        ):
            cached = dict(_history_cache["payload"])
            cached["cached_age_s"] = round(now - _history_cache["ts"], 1)
            return jsonify(cached)

        by_run: dict = {}
        polled = _current_servers()
        with ThreadPoolExecutor(max_workers=max(1, len(polled))) as pool:

            def _hist(s):
                try:
                    host, port_str = s.rsplit(":", 1)
                    r = _req.get(f"http://{host}:{port_str}/server/orchestrator_history", timeout=8)
                    return s, (r.json() if r.ok else None)
                except Exception:
                    return s, None

            for f in pool.map(_hist, polled):
                server, data = f
                if not data or not data.get("entries"):
                    continue
                try:
                    local_port = int(server.rsplit(":", 1)[1])
                except (ValueError, IndexError):
                    local_port = None
                osmo_url = _osmo_url_for(server)
                for e in data["entries"]:
                    rn = e.get("run_name")
                    if not rn:
                        continue
                    row = by_run.setdefault(
                        rn,
                        {
                            "run_name": rn,
                            "experiment_name": e.get("experiment_name"),
                            "learner_name": e.get("learner_name"),
                            "rollout_name": e.get("rollout_name"),
                            "learner_gpus": e.get("learner_gpus"),
                            "envs_per_rollout": e.get("envs_per_rollout"),
                            "total_rollouts": e.get("total_rollouts"),
                            "mtime": e.get("mtime"),
                            "active": False,
                            "wandb_url": e.get("wandb_url"),
                            "servers": [],
                        },
                    )
                    row["active"] = row["active"] or bool(e.get("active"))
                    row["mtime"] = max(row.get("mtime") or 0, e.get("mtime") or 0)
                    if e.get("wandb_url") and not row.get("wandb_url"):
                        row["wandb_url"] = e["wandb_url"]
                    row["servers"].append(
                        {
                            "server": server,
                            "local_port": local_port,
                            "osmo_url": osmo_url,
                        }
                    )
        rows = sorted(by_run.values(), key=lambda r: r["mtime"] or 0, reverse=True)
        payload = {"runs": rows}
        _history_cache["payload"] = payload
        _history_cache["ts"] = _time.time()
        return jsonify({**payload, "cached_age_s": 0})

    # Optional agent snapshots are read from
    # ``~/.cache/dex_scale/agent_notes.json``. Schema (v1)::
    #
    #     {
    #       "schema_version": 1,
    #       "ts": "2026-06-03T13:45:12Z",   # when this snapshot was written
    #       "tick": 7,                       # monotonic tick counter
    #       "board": "<plain-text board>",   # the fixed-width board block
    #       "recap": "<one-line summary>",   # the ``※ recap:`` line
    #       "actions": [                     # rolling buffer of last ~20
    #         {"ts": "...", "cmd": "...", "result": "ok|fail|…", "group": "…"}
    #       ],
    #       "next_check_at": "2026-06-03T13:55:00Z"
    #     }
    #
    # Missing file → return empty payload so the Home section just hides.
    _AGENT_NOTES_PATH = Path.home() / ".cache" / "dex_scale" / "agent_notes.json"

    @app.route("/api/agent_notes")
    def api_agent_notes():
        try:
            with open(_AGENT_NOTES_PATH) as f:
                payload = json.load(f)
            payload["_present"] = True
            payload["_mtime"] = _AGENT_NOTES_PATH.stat().st_mtime
            return jsonify(payload)
        except FileNotFoundError:
            return jsonify({"_present": False})
        except (OSError, ValueError) as e:
            return jsonify({"_present": False, "_error": str(e)})

    _ROOT = repo_root or _REPO_ROOT

    # Policy Library entries record task + checkpoint but not the script that registers
    # the task on a worker; workflow scripts name tasks in registrations or usage examples.
    _WORKFLOWS_DIR = _ROOT / "scripts" / "workflows"

    def _workflow_sources() -> list[tuple[str, str]]:
        """``(relative path, text)`` of every workflow script, read once per request."""
        if not _WORKFLOWS_DIR.is_dir():
            return []
        sources = []
        for script in sorted(_WORKFLOWS_DIR.glob("*.py")):
            try:
                sources.append((str(script.relative_to(_ROOT)), script.read_text(errors="replace")))
            except OSError:
                continue
        return sources

    def _setup_scripts_for(task: str | None, sources: list[tuple[str, str]]) -> list[str]:
        if not task:
            return []
        pattern = re.compile(r"(?<![\w-])" + re.escape(task) + r"(?![\w-])")
        return [path for path, text in sources if pattern.search(text)]

    def _library_rows() -> list[dict]:
        """Policy Library entries with the scripts that register their tasks."""
        import yaml as _yaml

        from dex_scale.cluster.commands.policy import library_root

        rows = []
        library = library_root()
        if library.exists():
            sources = _workflow_sources()
            for p in sorted(library.glob("*/*.yaml")):
                try:
                    row = _yaml.safe_load(p.read_text()) or {}
                except (OSError, _yaml.YAMLError):
                    continue
                row.setdefault("setup_scripts", _setup_scripts_for(row.get("task"), sources))
                rows.append(row)
        return rows

    @app.route("/api/policies")
    def api_policies():
        return jsonify({"policies": _library_rows()})

    # One OSMO port-forward round trip is 1.5-3 s when healthy and tens of
    # seconds during a handshake flap; 5 s marked healthy servers unreachable.
    def _q(s):
        try:
            client = DexScaleClient(s, timeout=_STATUS_TIMEOUT_S)
            return s, client.server_state()
        except DexScaleClientError:
            return s, None

    # Evaluations: every run (active or finished) that has an ``eval/eval.json``,
    # coalesced by run_name across servers. Same TTL rationale as /api/history.
    _eval_cache: dict = {"ts": 0.0, "payload": None}
    _EVAL_TTL_S = 15.0

    @app.route("/api/evaluations")
    def api_evaluations():

        now = _time.time()
        if (
            request.args.get("fresh") != "1"
            and _eval_cache["payload"] is not None
            and (now - _eval_cache["ts"]) < _EVAL_TTL_S
        ):
            cached = dict(_eval_cache["payload"])
            cached["cached_age_s"] = round(now - _eval_cache["ts"], 1)
            return jsonify(cached)

        def _fetch(s):
            host, port_str = s.rsplit(":", 1)
            state = hist = None
            try:
                r = _req.get(f"http://{host}:{port_str}/server/state", timeout=8)
                state = r.json() if r.ok else None
            except Exception:
                pass
            try:
                r = _req.get(f"http://{host}:{port_str}/server/orchestrator_history", timeout=8)
                hist = r.json() if r.ok else None
            except Exception:
                pass
            return s, state, hist

        by_run: dict = {}
        polled = _current_servers()
        with ThreadPoolExecutor(max_workers=max(1, len(polled))) as pool:
            for server, state, hist in pool.map(_fetch, polled):
                entries = []
                for job in (state or {}).get("active_jobs") or []:
                    if job.get("evaluation"):
                        entries.append((job, True, (job.get("metrics") or {}).get("wandb_url")))
                for e in (hist or {}).get("entries") or []:
                    if e.get("evaluation"):
                        entries.append((e, bool(e.get("active")), e.get("wandb_url")))
                for e, active, wandb_url in entries:
                    rn = e.get("run_name")
                    if not rn:
                        continue
                    row = by_run.setdefault(
                        rn,
                        {
                            "run_name": rn,
                            "experiment_name": e.get("experiment_name"),
                            "active": False,
                            "wandb_url": None,
                            "evaluation": None,
                            "servers": [],
                        },
                    )
                    row["active"] = row["active"] or active
                    row["wandb_url"] = row["wandb_url"] or wandb_url
                    ev = e["evaluation"]
                    if row["evaluation"] is None or (ev.get("count", 0) > row["evaluation"].get("count", 0)):
                        row["evaluation"] = ev
                    if not any(x["server"] == server for x in row["servers"]):
                        row["servers"].append({"server": server, "osmo_url": _osmo_url_for(server)})
        rows = sorted(
            by_run.values(),
            key=lambda r: (
                (r["evaluation"].get("latest") or r["evaluation"].get("latest_clip") or {}).get("timestamp") or 0
            ),
            reverse=True,
        )
        payload = {"runs": rows}
        _eval_cache["payload"] = payload
        _eval_cache["ts"] = _time.time()
        return jsonify({**payload, "cached_age_s": 0})

    @app.route("/api/run_eval", methods=["POST"])
    def api_run_eval():
        """Forward an on-demand evaluation to the server hosting the experiment."""
        d = request.get_json(silent=True) or {}
        server, exp = d.pop("server", None), d.pop("experiment_name", None)
        if not server or not exp:
            return jsonify({"status": "error", "message": "Missing server or experiment_name"}), 400
        try:
            result = DexScaleClient(server, timeout=30).run_evaluation(exp, d)
        except DexScaleClientError as e:
            return jsonify({"status": "error", "message": str(e)}), 502
        _eval_cache["ts"] = 0.0
        return jsonify(result)

    def _no_recorder():
        return jsonify(
            {
                "status": "error",
                "recorders": [],
                "message": "this dashboard was started without --recorder HOST:PORT; "
                "the Policy Player drives only that worker",
            }
        ), 409

    @app.route("/api/recorder")
    def api_recorder():
        """The bound recorder worker, described by its own /info and /status, with its viewer URL."""
        from dex_scale.server import recorder_control as rc

        if recorder is None:
            return _no_recorder()
        try:
            return jsonify(
                {
                    "status": "success",
                    "recorders": [rc.direct_recorder(recorder, viewer_url=viewer_url)],
                    "host": recorder.rsplit(":", 1)[0],
                }
            )
        except RuntimeError as e:
            return jsonify({"status": "error", "message": str(e), "recorders": []}), 409
        except Exception as e:
            return jsonify({"status": "error", "message": f"{recorder}: {e}", "recorders": []}), 502

    @app.route("/api/recorder/play", methods=["POST"])
    def api_recorder_play():
        """Play a checkpoint on the bound recorder worker."""
        from dex_scale.server import recorder_control as rc

        if recorder is None:
            return _no_recorder()
        try:
            play = rc.PlayRequest.from_dict(request.get_json(silent=True) or {})
            if not play.setup_scripts:
                # A Dextrah task only exists on the worker after its workflow script registers it;
                # the empty field is the usual cause of "Environment ... doesn't exist".
                candidates = _setup_scripts_for(play.task, _workflow_sources())
                if candidates:
                    raise ValueError(
                        f"task {play.task!r} needs a setup script to register it on the worker; "
                        f"fill 'Setup scripts' with one of: {', '.join(candidates)}"
                    )
            result = rc.direct_play(recorder, play, viewer_url=viewer_url)
        except (ValueError, TypeError) as e:
            return jsonify({"status": "error", "message": str(e)}), 400
        except RuntimeError as e:
            return jsonify({"status": "error", "message": str(e)}), 409
        except Exception as e:
            return jsonify({"status": "error", "message": f"{recorder}: {e}"}), 502
        message = f"playing {play.checkpoint} on {recorder}"
        if result.get("pins"):
            message += " · pinned " + ", ".join(f"{r}@{c[:12]}" for r, c in sorted(result["pins"].items()))
        if result.get("warnings"):
            message += " · ⚠ " + "; ".join(result["warnings"])
        return jsonify({"status": "success", "message": message, **result})

    @app.route("/api/recorder/stop", methods=["POST"])
    def api_recorder_stop():
        from dex_scale.server import recorder_control as rc

        if recorder is None:
            return _no_recorder()
        try:
            return jsonify({"status": "success", "message": "stop requested", "results": rc.direct_stop(recorder)})
        except Exception as e:
            return jsonify({"status": "error", "message": f"{recorder}: {e}"}), 502

    # Server controls: restart one server's pool, or kill the server (cancel its OSMO
    # workflow when it runs on OSMO, stop the local pool owner otherwise).
    def _known_server(server: str | None) -> bool:
        return bool(server) and server in _current_servers()

    @app.route("/api/server/restart_pool", methods=["POST"])
    def api_server_restart_pool():
        server = (request.get_json(silent=True) or {}).get("server")
        if not _known_server(server):
            return jsonify({"status": "error", "message": f"unknown server {server!r}"}), 400
        try:
            result = DexScaleClient(server, timeout=60).pool_restart()
        except DexScaleClientError as e:
            return jsonify({"status": "error", "message": str(e)}), 502
        return jsonify({"status": "success", "message": f"{server}: {result.get('message', 'pool restart requested')}"})

    @app.route("/api/server/kill", methods=["POST"])
    def api_server_kill():
        server = (request.get_json(silent=True) or {}).get("server")
        if not _known_server(server):
            return jsonify({"status": "error", "message": f"unknown server {server!r}"}), 400
        workflow, _task = _osmo_entry_for(server)
        if workflow:
            siblings = sorted(
                f"{server.rsplit(':', 1)[0]}:{port}" for port, (wf, _t) in port_to_workflow.items() if wf == workflow
            )
            try:
                cancel_osmo_workflow(workflow)
            except RuntimeError as e:
                return jsonify({"status": "error", "message": str(e)}), 502
            return jsonify(
                {
                    "status": "success",
                    "message": f"cancelled OSMO workflow {workflow} ({', '.join(siblings)})",
                    "workflow": workflow,
                    "servers": siblings,
                }
            )
        try:
            result = DexScaleClient(server, timeout=30).pool_stop()
        except DexScaleClientError as e:
            return jsonify({"status": "error", "message": str(e)}), 502
        return jsonify({"status": "success", "message": f"{server}: {result.get('message', 'pool stop requested')}"})

    @app.route("/api/osmo/consolidate", methods=["POST"])
    def api_osmo_consolidate():
        """Registry and tunnels made to match running OSMO workflows; see commands.osmo.run_osmo_consolidate."""
        from dex_scale.cluster.commands.osmo import run_osmo_consolidate

        try:
            result = run_osmo_consolidate()
        except Exception as e:
            return jsonify({"ok": False, "status": "error", "message": str(e)}), 502
        result["status"] = "success" if result["ok"] else "error"
        result["discovery"] = discover is not None
        return jsonify(result)

    # Tasks: everything dex-scale knows about a task without a simulator — the experiment
    # configs that train it, the workflow script that registers it, Policy Library entries,
    # run history and live jobs across servers, and the latest evaluation.
    _tasks_cache: dict = {"ts": 0.0, "payload": None}
    _TASKS_TTL_S = 60.0
    _EXPERIMENTS_DIR = _ROOT / "experiments" / "configs"

    def _fetch_server_runs(server: str) -> tuple[list[dict], list[dict]]:

        host, port_str = server.rsplit(":", 1)
        jobs, hist = [], []
        try:
            r = _req.get(f"http://{host}:{port_str}/server/state", timeout=8)
            jobs = (r.json().get("active_jobs") or []) if r.ok else []
        except Exception:
            pass
        try:
            r = _req.get(f"http://{host}:{port_str}/server/orchestrator_history", timeout=8)
            hist = (r.json().get("entries") or []) if r.ok else []
        except Exception:
            pass
        return jobs, hist

    @app.route("/api/tasks")
    def api_tasks():

        now = _time.time()
        if (
            request.args.get("fresh") != "1"
            and _tasks_cache["payload"] is not None
            and now - _tasks_cache["ts"] < _TASKS_TTL_S
        ):
            cached = dict(_tasks_cache["payload"])
            cached["cached_age_s"] = round(now - _tasks_cache["ts"], 1)
            return jsonify(cached)

        experiments = (
            [load_experiment_summary(p, _ROOT) for p in sorted(_EXPERIMENTS_DIR.glob("*.py"))]
            if _EXPERIMENTS_DIR.is_dir()
            else []
        )
        library = _library_rows()
        sources = _workflow_sources()
        tasks: dict[str, dict] = {}

        def row(task: str) -> dict:
            return tasks.setdefault(
                task,
                {
                    "task": task,
                    "registered_by": _setup_scripts_for(task, sources),
                    "experiments": [],
                    "policies": [],
                    "runs": {"total": 0, "active": 0, "last_mtime": None, "recent": []},
                    "latest_eval": None,
                },
            )

        for e in experiments:
            for task in e.get("tasks") or []:
                row(task)["experiments"].append(e)
        for p in library:
            if p.get("task"):
                row(p["task"])["policies"].append(
                    {
                        "name": p.get("name"),
                        "checkpoint": p.get("checkpoint"),
                        "wandb_url": p.get("wandb_url"),
                        "metrics": p.get("metrics") or {},
                    }
                )
        by_name = {e.get("name"): e.get("tasks") or [] for e in experiments if e.get("name")}
        seen_runs: set[tuple[str, str, str]] = set()
        polled = _current_servers()
        with ThreadPoolExecutor(max_workers=max(1, len(polled))) as pool:
            for server, (jobs, hist) in zip(polled, pool.map(_fetch_server_runs, polled), strict=False):
                for job in jobs:
                    for task in (job.get("task_rollout_counts") or {}).keys():
                        key = (task, "live", job.get("run_name") or job.get("experiment_name") or "")
                        if key in seen_runs:
                            continue
                        seen_runs.add(key)
                        row(task)["runs"]["active"] += 1
                for e in hist:
                    run_tasks = e.get("tasks") or by_name.get(e.get("experiment_name")) or []
                    for task in run_tasks:
                        key = (task, "hist", e.get("run_name") or "")
                        if key in seen_runs:
                            continue
                        seen_runs.add(key)
                        r = row(task)["runs"]
                        r["total"] += 1
                        if e.get("mtime") and (r["last_mtime"] is None or e["mtime"] > r["last_mtime"]):
                            r["last_mtime"] = e["mtime"]
                        r["recent"].append(
                            {
                                "run_name": e.get("run_name"),
                                "server": server,
                                "wandb_url": e.get("wandb_url"),
                                "active": bool(e.get("active")),
                                "mtime": e.get("mtime"),
                            }
                        )
                        ev = e.get("evaluation")
                        if ev and ev.get("latest"):
                            latest = {**ev["latest"], "run_name": e.get("run_name")}
                            cur = row(task)["latest_eval"]
                            if cur is None or (latest.get("timestamp") or 0) > (cur.get("timestamp") or 0):
                                row(task)["latest_eval"] = latest
        for t in tasks.values():
            t["runs"]["recent"].sort(key=lambda x: x.get("mtime") or 0, reverse=True)
            t["runs"]["recent"] = t["runs"]["recent"][:5]
        payload = {"tasks": sorted(tasks.values(), key=lambda t: t["task"]), "experiment_count": len(experiments)}
        _tasks_cache["payload"] = payload
        _tasks_cache["ts"] = _time.time()
        return jsonify({**payload, "cached_age_s": 0})

    @app.route("/api/launch", methods=["POST"])
    def api_launch():
        """Start `dex_scale launch <config> --servers ...` detached from this dashboard host; follow it in Jobs."""

        d = request.get_json(silent=True) or {}
        config, chosen = d.get("config"), d.get("servers") or []
        if not config or not chosen:
            return jsonify({"status": "error", "message": "config and at least one server are required"}), 400
        cfg_path = (_ROOT / config).resolve()
        if not cfg_path.is_file() or _EXPERIMENTS_DIR.resolve() not in cfg_path.parents:
            return jsonify(
                {"status": "error", "message": f"config must be a file under experiments/configs: {config}"}
            ), 400
        cmd = [sys.executable, "-m", "dex_scale", "launch", str(cfg_path), "--servers", *chosen]
        overrides = d.get("set") or []
        for item in overrides:
            if "=" not in item:
                return jsonify({"status": "error", "message": f"override must be key=value: {item}"}), 400
        if overrides:
            cmd.extend(["--set", *overrides])
        if d.get("rollout_stage"):
            cmd.extend(["--rollout_stage", str(d["rollout_stage"])])
        log_dir = _ROOT / "logs" / "dashboard_launches"
        log_dir.mkdir(parents=True, exist_ok=True)
        log = log_dir / f"{cfg_path.stem}_{_time.strftime('%Y%m%d_%H%M%S')}.log"
        with open(log, "w") as out:
            out.write("$ " + " ".join(cmd) + "\n")
            out.flush()
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=str(_ROOT), start_new_session=True)
        return jsonify(
            {
                "status": "success",
                "message": f"launch started (pid {proc.pid}) on {', '.join(chosen)}",
                "pid": proc.pid,
                "log": str(log.relative_to(_ROOT)),
                "command": cmd,
            }
        )

    @app.route("/api/record_clip", methods=["POST"])
    def api_record_clip():
        """Ask the experiment's dormant recorder (on the owning server) for a clip now."""
        d = request.get_json(silent=True) or {}
        server, exp = d.pop("server", None), d.pop("experiment_name", None)
        if not server or not exp:
            return jsonify({"status": "error", "message": "Missing server or experiment_name"}), 400
        try:
            result = DexScaleClient(server, timeout=15).record_clip(exp, d)
        except DexScaleClientError as e:
            return jsonify({"status": "error", "message": str(e)}), 502
        return jsonify(result)

    @app.route("/api/eval_clip")
    def api_eval_clip():
        """Stream one clip from the owning server; the browser cannot reach worker hosts directly."""
        from flask import Response, stream_with_context

        server, run, file = request.args.get("server"), request.args.get("run"), request.args.get("file")
        if not all([server, run, file]):
            return jsonify({"error": "Missing server, run or file"}), 400
        if server not in _current_servers():
            return jsonify({"error": "Clip server is not a configured DexScaleServer"}), 400
        if any(part in {".", ".."} or "/" in part or "\\" in part for part in (run, file)):
            return jsonify({"error": "Invalid run or clip filename"}), 400

        try:
            upstream = _req.get(
                f"http://{server}/experiments/{quote(run, safe='')}/eval/clips/{quote(file, safe='')}",
                stream=True,
                timeout=30,
                allow_redirects=False,
            )
        except Exception as e:
            return jsonify({"error": str(e)}), 502
        if upstream.status_code != 200:
            upstream.close()
            return jsonify({"error": f"upstream HTTP {upstream.status_code}"}), 502
        headers = {k: v for k, v in upstream.headers.items() if k.lower() in ("content-length", "content-type")}

        def chunks():
            try:
                yield from upstream.iter_content(chunk_size=1 << 16)
            finally:
                upstream.close()

        return Response(stream_with_context(chunks()), headers=headers, mimetype="video/mp4")

    return app


def run_web_dashboard(
    servers: list[str],
    port: int = 8080,
    *,
    host: str = "127.0.0.1",
    discover: Callable[[], list[str]] | None = None,
    recorder: str | None = None,
    viewer_url: str | None = None,
):

    app = create_web_dashboard_app(servers, host=host, discover=discover, recorder=recorder, viewer_url=viewer_url)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host.lower() == "localhost"
    if not loopback:
        print(
            f"Warning: dashboard at {host}:{port} exposes unauthenticated control endpoints. "
            "Anyone who can reach it can control jobs and OSMO workflows using this host's credentials.",
            file=sys.stderr,
        )
    url_host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    if ":" in url_host:
        url_host = f"[{url_host}]"
    print(f"\n  DexScale Dashboard: http://{url_host}:{port}")
    if discover is None:
        print(f"  Monitoring {len(servers)} server(s)")
    else:
        print(f"  Monitoring {len(servers)} server(s); the registry is re-read on every poll")
    if recorder:
        print(f"  Policy Player → recorder worker {recorder}" + (f" (viewer {viewer_url})" if viewer_url else ""))
    print("  Press Ctrl+C to stop\n")
    app.run(host=host, port=port, debug=False)
