"use client";
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import Icon from "./Icon";

const POINT_SIZE = 0.018;
const LOW = new THREE.Color("#6f8a58");   // bottom of the object: muted green
const HIGH = new THREE.Color("#e6f5c8");  // top: pale lime, so height reads at a glance

// The 3D viewport: a three.js scene that spins one point cloud.
// The scene is made once (first useEffect). New points swap the cloud (second one).
// While `working` is true (recognising), the points twinkle softly and the cloud spins faster.
export default function PointCloudViewer({ points, title, working, onDropScan }) {
  const boxRef = useRef(null);
  const three = useRef(null);           // scene objects, kept between renders without causing re-renders
  const workingRef = useRef(working);   // the animation loop reads this every frame
  const [zoom, setZoom] = useState(100);
  const [dragOver, setDragOver] = useState(false);
  workingRef.current = working;

  useEffect(() => {
    const box = boxRef.current;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    box.prepend(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
    camera.position.set(1.6, 1.0, 2.6);
    const baseDistance = camera.position.length();
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.autoRotate = true;
    controls.autoRotateSpeed = 1.2;
    // The mouse wheel scrolls the page; Ctrl/Cmd + wheel (or a trackpad pinch, which sends ctrlKey) zooms.
    // Otherwise the viewer would swallow the scroll and you could not reach the panel below it.
    controls.enableZoom = false;
    controls.minDistance = baseDistance / 4;
    controls.maxDistance = baseDistance * 3;
    controls.saveState();
    controls.addEventListener("change", () => setZoom(Math.round((baseDistance / camera.position.length()) * 100)));
    const onWheel = (e) => {
      if (!(e.ctrlKey || e.metaKey)) return;
      e.preventDefault();
      const factor = Math.exp(-e.deltaY * 0.002);
      camera.position.setLength(THREE.MathUtils.clamp(camera.position.length() / factor, controls.minDistance, controls.maxDistance));
      controls.update();
    };
    renderer.domElement.addEventListener("wheel", onWheel, { passive: false });
    const t = { scene, camera, controls, cloud: null, baseColours: null, bornAt: 0, wasWorking: false, baseDistance };
    three.current = t;

    const resize = () => {
      const w = box.clientWidth, h = box.clientHeight;
      if (!w || !h) return;
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(box);
    resize();

    let frame;
    const animate = (now) => {
      frame = requestAnimationFrame(animate);
      if (t.cloud) {
        // grow-in: points swell from nothing over 700 ms when a new scan is shown
        const grow = Math.min(1, (now - t.bornAt) / 700);
        const eased = 1 - Math.pow(1 - grow, 3);
        t.cloud.material.size = POINT_SIZE * eased;
        t.cloud.scale.setScalar(0.8 + 0.2 * eased);
        if (workingRef.current) paintTwinkle(t, now);
        else if (t.wasWorking) restoreColours(t);
        t.wasWorking = workingRef.current;
      }
      // ease the spin speed towards 4 while working, back to 1.2 after
      controls.autoRotateSpeed += ((workingRef.current ? 4 : 1.2) - controls.autoRotateSpeed) * 0.05;
      controls.update();
      renderer.render(scene, camera);
    };
    frame = requestAnimationFrame(animate);

    return () => {   // cleanup when the component goes away
      cancelAnimationFrame(frame);
      observer.disconnect();
      renderer.domElement.removeEventListener("wheel", onWheel);
      controls.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, []);

  useEffect(() => {
    const t = three.current;
    if (!t) return;
    if (t.cloud) {
      t.scene.remove(t.cloud);
      t.cloud.geometry.dispose();
      t.cloud.material.dispose();
      t.cloud = null;
    }
    if (!points) return;
    const positions = new Float32Array(points.length * 3);
    const colours = new Float32Array(points.length * 3);
    const tmp = new THREE.Color();
    points.forEach((p, i) => {
      positions.set([p[0], p[1], p[2]], i * 3);
      tmp.copy(LOW).lerp(HIGH, (p[1] + 1) / 2);
      colours.set([tmp.r, tmp.g, tmp.b], i * 3);
    });
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(colours, 3));
    t.cloud = new THREE.Points(geometry, new THREE.PointsMaterial({ size: 0, vertexColors: true }));
    t.baseColours = colours.slice();
    t.bornAt = performance.now();
    t.scene.add(t.cloud);
    t.controls.reset();
  }, [points]);

  function zoomBy(factor) {
    const { camera, controls } = three.current;
    const distance = THREE.MathUtils.clamp(camera.position.length() / factor, controls.minDistance, controls.maxDistance);
    camera.position.setLength(distance);
    controls.update();
  }

  return (
    <div className={`glow viewport-wrap ${working ? "working" : ""}`}>
      <div className="viewport">
        <div className="viewport-bar">
          <div>
            <p className="viewport-kicker">3D viewport</p>
            <p className="viewport-title">{title || "No scan selected"}</p>
          </div>
          <span className="viewport-mode">Point cloud</span>
        </div>
        <div
          ref={boxRef}
          className={`viewport-canvas ${dragOver ? "dragover" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            const i = Number(e.dataTransfer.getData("text/plain"));
            if (!Number.isNaN(i)) onDropScan(i);
          }}
        >
          {!points && <div className="viewport-empty">Choose a scan from the library,<br />or drop one here</div>}
          <div className="axes" aria-hidden>
            <span className="z-label">Z</span><i className="z-axis" /><i className="x-axis" /><span className="x-label">X</span>
          </div>
          {points && (
            <div className="viewport-info">
              <p className="points mono">{points.length.toLocaleString()} points shown</p>
              <p className="hint">Drag to rotate · Ctrl + scroll to zoom</p>
            </div>
          )}
          <div className="view-controls">
            <button onClick={() => three.current.controls.reset()} disabled={!points} aria-label="Reset view" title="Reset view"><Icon name="reset" /></button>
            <button onClick={() => zoomBy(1 / 1.25)} disabled={!points} aria-label="Zoom out" title="Zoom out"><Icon name="minus" /></button>
            <span className="zoom mono">{zoom}%</span>
            <button onClick={() => zoomBy(1.25)} disabled={!points} aria-label="Zoom in" title="Zoom in"><Icon name="plus" /></button>
          </div>
        </div>
      </div>
    </div>
  );
}

// Twinkle: each point gets its own random phase and its brightness drifts between about 70 % and 130 %,
// like light glinting off the surface. Phases are made once per cloud.
function paintTwinkle(t, now) {
  const colours = t.cloud.geometry.attributes.color;
  const base = t.baseColours;
  if (!t.phases || t.phases.length !== colours.count) t.phases = Float32Array.from({ length: colours.count }, () => Math.random() * Math.PI * 2);
  for (let i = 0; i < colours.count; i++) {
    const k = 1 + 0.3 * Math.sin(now / 260 + t.phases[i]);
    colours.setXYZ(i, Math.min(1, base[i * 3] * k), Math.min(1, base[i * 3 + 1] * k), Math.min(1, base[i * 3 + 2] * k));
  }
  colours.needsUpdate = true;
}

function restoreColours(t) {
  t.cloud.geometry.attributes.color.array.set(t.baseColours);
  t.cloud.geometry.attributes.color.needsUpdate = true;
}
