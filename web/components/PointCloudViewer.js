"use client";
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

// A spinning three.js view of one point cloud, coloured by height so the shape reads well.
// The three.js scene is created once (first useEffect); the cloud is swapped when `points` changes (second one).
export default function PointCloudViewer({ points, label, onDropScan }) {
  const boxRef = useRef(null);
  const three = useRef(null); // { scene, controls, cloud } kept between renders without re-rendering
  const [dragOver, setDragOver] = useState(false);

  useEffect(() => {
    const box = boxRef.current;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(window.devicePixelRatio);
    box.append(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
    camera.position.set(1.6, 1.0, 2.6);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.autoRotate = true;
    controls.autoRotateSpeed = 1.2;
    controls.saveState();
    three.current = { scene, controls, cloud: null };

    const resize = () => {
      const w = box.clientWidth, h = box.clientHeight;
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(resize); // also catches layout changes, not only window resizes
    observer.observe(box);
    resize();

    let frame;
    const animate = () => {
      frame = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    // cleanup: React calls this when the component goes away
    return () => {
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
    const low = new THREE.Color("#3fb7c9"), high = new THREE.Color("#f2b84b"), tmp = new THREE.Color();
    points.forEach((p, i) => {
      positions.set([p[0], p[1], p[2]], i * 3);
      tmp.copy(low).lerp(high, (p[1] + 1) / 2);
      colours.set([tmp.r, tmp.g, tmp.b], i * 3);
    });
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(colours, 3));
    t.cloud = new THREE.Points(geometry, new THREE.PointsMaterial({ size: 0.018, vertexColors: true }));
    t.scene.add(t.cloud);
    t.controls.reset();
  }, [points]);

  return (
    <div
      ref={boxRef}
      className={`viewer ${dragOver ? "dragover" : ""}`}
      onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        const i = Number(e.dataTransfer.getData("text/plain"));
        if (!Number.isNaN(i)) onDropScan(i);
      }}
    >
      {!points && <div className="viewer-empty">Drop a scan here</div>}
      {label && <div className="scan-label">{label}</div>}
    </div>
  );
}
