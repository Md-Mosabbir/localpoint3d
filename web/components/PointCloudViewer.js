"use client";
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

const POINT_SIZE = 0.018;
const LOW = new THREE.Color("#6f8a58");   // bottom of the object: muted green
const HIGH = new THREE.Color("#e6f5c8");  // top: pale lime, so height reads at a glance

// The 3D viewport: a three.js scene that spins one point cloud.
// The scene is made once (first useEffect). New points swap the cloud (second one).
// While `working` is true (recognising), a rainbow band sweeps up and down the cloud.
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
    controls.minDistance = baseDistance / 4;
    controls.maxDistance = baseDistance * 3;
    controls.saveState();
    controls.addEventListener("change", () => setZoom(Math.round((baseDistance / camera.position.length()) * 100)));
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
        if (workingRef.current) paintSweep(t, now);
        else if (t.wasWorking) restoreColours(t);
        t.wasWorking = workingRef.current;
      }
      controls.update();
      renderer.render(scene, camera);
    };
    frame = requestAnimationFrame(animate);

    return () => {   // cleanup when the component goes away
      cancelAnimationFrame(frame);
      observer.disconnect();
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
    <div className={`viewport-wrap ${working ? "working" : ""}`}>
      <div className="viewport">
        <div className="viewport-bar">
          <div>
            <p className="viewport-kicker">3D VIEWPORT</p>
            <p className="viewport-title">{title || "No scan selected"}</p>
          </div>
          <span className="pill">Point cloud</span>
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
          <div className="beam" aria-hidden />
          {!points && <div className="viewport-empty">Choose a scan from the library,<br />or drop one here</div>}
          <div className="axes" aria-hidden>
            <span className="z-label">Z</span><i className="z-axis" /><i className="x-axis" /><span className="x-label">X</span>
          </div>
          {points && (
            <div className="viewport-info">
              <p className="points">{points.length.toLocaleString()} points shown</p>
              <p className="hint">Drag to rotate · scroll to zoom</p>
            </div>
          )}
          <div className="view-controls">
            <button onClick={() => three.current.controls.reset()} disabled={!points} aria-label="Reset view" title="Reset view">↺</button>
            <button onClick={() => zoomBy(1 / 1.25)} disabled={!points} aria-label="Zoom out" title="Zoom out">−</button>
            <span className="zoom">{zoom}%</span>
            <button onClick={() => zoomBy(1.25)} disabled={!points} aria-label="Zoom in" title="Zoom in">+</button>
          </div>
        </div>
      </div>
    </div>
  );
}

// A rainbow band moves up and down the object (y from -1 to 1); points near it light up, the rest dim.
const sweepColour = new THREE.Color();
function paintSweep(t, now) {
  const colours = t.cloud.geometry.attributes.color;
  const positions = t.cloud.geometry.attributes.position.array;
  const band = Math.sin(now / 520) * 1.05;   // band height, swinging between -1.05 and 1.05
  for (let i = 0; i < colours.count; i++) {
    const y = positions[i * 3 + 1], x = positions[i * 3];
    const near = Math.max(0, 1 - Math.abs(y - band) / 0.18);
    const base = t.baseColours;
    if (near > 0) {
      sweepColour.setHSL(((x + 1) / 2 * 0.8 + now / 4000) % 1, 0.85, 0.65);
      colours.setXYZ(i,
        base[i * 3] * 0.35 * (1 - near) + sweepColour.r * near,
        base[i * 3 + 1] * 0.35 * (1 - near) + sweepColour.g * near,
        base[i * 3 + 2] * 0.35 * (1 - near) + sweepColour.b * near);
    } else {
      colours.setXYZ(i, base[i * 3] * 0.35, base[i * 3 + 1] * 0.35, base[i * 3 + 2] * 0.35);
    }
  }
  colours.needsUpdate = true;
}

function restoreColours(t) {
  t.cloud.geometry.attributes.color.array.set(t.baseColours);
  t.cloud.geometry.attributes.color.needsUpdate = true;
}
