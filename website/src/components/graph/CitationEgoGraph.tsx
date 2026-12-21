import React, {useEffect, useRef, useState} from 'react';
import BrowserOnly from '@docusaurus/BrowserOnly';
import {useColorMode} from '@docusaurus/theme-common';
import data from './attentionEgo';
import styles from './styles.module.css';

// Categorical slots (validated light/dark pairs); the 6th group folds into gray.
const GROUP_COLORS: Record<string, {light: string; dark: string}> = {
  'Transformer core & lineage': {light: '#2a78d6', dark: '#59c2ff'},
  'Neural machine translation': {light: '#1baf7a', dark: '#95e6cb'},
  'BERT & pretraining': {light: '#eda100', dark: '#ffb454'},
  'Vision & scaled training': {light: '#008300', dark: '#aad94c'},
  'Self-attention applications': {light: '#4a3aa7', dark: '#d2a6ff'},
  Other: {light: '#8a8880', dark: '#8b95a3'},
};

function color(group: string, mode: 'light' | 'dark'): string {
  return (GROUP_COLORS[group] ?? GROUP_COLORS.Other)[mode];
}

function EgoCanvas(): React.ReactElement {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const labelRef = useRef<HTMLDivElement | null>(null);
  const {colorMode} = useColorMode();
  const [focus, setFocus] = useState<{id: string | null; pinned: boolean}>({id: null, pinned: false});
  // Sigma's event handlers and reducers outlive individual React renders.
  const focusRef = useRef(focus);

  useEffect(() => {
    const container = containerRef.current;
    const label = labelRef.current;
    if (container == null || label == null) {
      return undefined;
    }
    let disposed = false;
    let renderer: {kill: () => void; redraw: () => void} | null = null;

    const start = () => Promise.all([import('graphology'), import('sigma')]).then(
      ([{default: Graph}, {default: Sigma, DEFAULT_STYLES}]) => {
        if (disposed || containerRef.current == null) {
          return;
        }
        const maxDegree = Math.max(...data.nodes.map((n) => n.degree));
        const graph = new Graph();
        for (const n of data.nodes) {
          graph.addNode(n.id, {
            x: n.x,
            y: n.y,
            size: 3 + 11 * Math.sqrt(n.degree / maxDegree),
            color: color(n.group, colorMode),
          });
        }
        for (const [src, dst] of data.edges) {
          if (!graph.hasEdge(src, dst)) {
            graph.addEdge(src, dst);
          }
        }
        const dark = colorMode === 'dark';
        const edgeColor = dark ? '#343b4a' : '#d9d8d3';
        const dimmed = dark ? '#1b1f29' : '#e4e3de';
        const highlight = dark ? '#e6b450' : '#52514e';
        const sigma = new Sigma(graph, container, {
          settings: {
            // Physics can refresh the graph while its tab has zero width.
            allowInvalidContainer: true,
            // Moving an outer node must not rescale the rest of the graph.
            autoRescale: 'once',
            renderLabels: false,
            itemSizesReference: 'screen',
          },
          styles: {
            nodes: [DEFAULT_STYLES.nodes, {backdropVisibility: 'hidden'}],
            edges: [DEFAULT_STYLES.edges, {color: edgeColor}],
          },
          nodeReducer: (node) => {
            const active = focusRef.current.id;
            if (active == null) return {};
            if (node === active) {
              return {highlighted: true, depth: 'topNodes', zIndex: 1};
            }
            return graph.areNeighbors(node, active) ? {zIndex: 1} : {color: dimmed};
          },
          edgeReducer: (edge) => {
            const active = focusRef.current.id;
            if (active == null) return {};
            return graph.hasExtremity(edge, active)
              ? {color: highlight, zIndex: 1}
              : {visibility: 'hidden'};
          },
        });

        // A single HTML label can wrap long titles and stays above the WebGL
        // layers when Sigma drops its hover state. Track pan, zoom and dragging
        // without a React render or a layout measurement on every frame.
        const positionLabel = () => {
          const active = focusRef.current.id;
          const node = active == null ? null : sigma.getNodeDisplayData(active);
          if (!node) {
            label.hidden = true;
            return;
          }
          const {x, y} = sigma.framedGraphToViewport(node);
          const {width, height} = sigma.getDimensions();
          label.hidden = x < 0 || x > width || y < 0 || y > height;
          const gap = sigma.scaleSize(node.size) + 6;
          const top = y < height / 2 ? `${y + gap}px` : `calc(${y - gap}px - 100%)`;
          label.style.transform = `translate(clamp(8px, ${x}px - 50%, ${width - 8}px - 100%), ${top})`;
        };
        sigma.on('afterRender', positionLabel);
        positionLabel();

        const showNode = (id: string | null, pinned = false) => {
          const previous = focusRef.current;
          if (id === previous.id && pinned === previous.pinned) return;
          focusRef.current = {id, pinned};
          setFocus(focusRef.current);
          if (id !== previous.id) sigma.scheduleRefresh();
        };

        // Viscoelastic jelly physics simulation
        interface PhysicsNode {
          id: string;
          x: number;
          y: number;
          homeX: number;
          homeY: number;
          vx: number;
          vy: number;
          fx: number;
          fy: number;
          mass: number;
          degree: number;
        }

        const physicsNodes = new Map<string, PhysicsNode>();
        for (const n of data.nodes) {
          const mass = 1.0 + 2.0 * Math.sqrt(n.degree / (maxDegree || 1));
          physicsNodes.set(n.id, {
            id: n.id,
            x: n.x,
            y: n.y,
            homeX: n.x,
            homeY: n.y,
            vx: 0,
            vy: 0,
            fx: 0,
            fy: 0,
            mass,
            degree: n.degree,
          });
        }

        const K_EDGE = 0.015;
        const physicsEdges = data.edges.map(([src, dst]) => {
          const u = physicsNodes.get(src)!;
          const v = physicsNodes.get(dst)!;
          return {
            u,
            v,
            stiffness: K_EDGE / Math.sqrt(Math.max(u.degree, v.degree, 1)),
            restLength: Math.hypot(v.homeX - u.homeX, v.homeY - u.homeY),
          };
        });

        let hovered: string | null = null;
        let draggedNodeId: string | null = null;
        let hasDragged = false;
        let dragStartPos: {x: number; y: number} | null = null;
        let animFrameId: number | null = null;

        const K_ANCHOR = 0.05;
        const DAMPING = 0.91;

        // The physics advances in fixed steps so the motion does not depend on
        // the display refresh rate; one step per frame at 120 Hz was the tuned
        // feel, and a 60 Hz display would otherwise rebound at half speed.
        const STEP_MS = 1000 / 120;
        const MAX_FRAME_MS = 100;
        let lastFrameMs: number | null = null;
        let accumulatedMs = 0;

        const integrate = () => {
          // Soft-saturating restoring force: smooth non-linear jelly elasticity
          for (const p of physicsNodes.values()) {
            if (p.id === draggedNodeId) {
              p.fx = 0;
              p.fy = 0;
              continue;
            }
            const dx = p.x - p.homeX;
            const dy = p.y - p.homeY;
            const d = Math.hypot(dx, dy);
            const factor = K_ANCHOR / (1 + d / 20);
            p.fx = -factor * dx;
            p.fy = -factor * dy;
          }

          // Viscoelastic edge spring coupling with soft saturation and degree scaling
          for (const {u, v, stiffness, restLength} of physicsEdges) {
            const dx = v.x - u.x;
            const dy = v.y - u.y;
            const dist = Math.hypot(dx, dy) || 0.001;
            const displacement = dist - restLength;
            const force = stiffness * displacement / (1 + Math.abs(displacement) / 15);

            const fx = (dx / dist) * force;
            const fy = (dy / dist) * force;

            if (u.id !== draggedNodeId) {
              u.fx += fx;
              u.fy += fy;
            }
            if (v.id !== draggedNodeId) {
              v.fx -= fx;
              v.fy -= fy;
            }
          }

          let maxVelocity = 0;
          let maxDisplacement = 0;

          // Mass-weighted acceleration and underdamped harmonic oscillation
          for (const p of physicsNodes.values()) {
            if (p.id === draggedNodeId) continue;

            const ax = p.fx / p.mass;
            const ay = p.fy / p.mass;
            p.vx = (p.vx + ax) * DAMPING;
            p.vy = (p.vy + ay) * DAMPING;

            p.x += p.vx;
            p.y += p.vy;

            const speed = Math.hypot(p.vx, p.vy);
            const dMag = Math.hypot(p.x - p.homeX, p.y - p.homeY);
            if (speed > maxVelocity) maxVelocity = speed;
            if (dMag > maxDisplacement) maxDisplacement = dMag;
          }

          return (
            draggedNodeId == null &&
            maxVelocity < 0.003 &&
            maxDisplacement < 0.015
          );
        };

        const stepSimulation = (frameMs: number) => {
          const elapsed = lastFrameMs == null ? STEP_MS : Math.min(frameMs - lastFrameMs, MAX_FRAME_MS);
          lastFrameMs = frameMs;
          accumulatedMs += elapsed;
          let settled = false;
          while (accumulatedMs >= STEP_MS && !settled) {
            settled = integrate();
            accumulatedMs -= STEP_MS;
          }
          // One Graphology event per frame schedules Sigma's node update, even
          // when several physics steps were needed to catch up.
          graph.updateEachNodeAttributes((id, attrs) => {
            const p = physicsNodes.get(id)!;
            if (settled) {
              p.x = p.homeX;
              p.y = p.homeY;
              p.vx = 0;
              p.vy = 0;
            }
            attrs.x = p.x;
            attrs.y = p.y;
            return attrs;
          }, {attributes: ['x', 'y']});

          if (settled) {
            animFrameId = null;
            lastFrameMs = null;
            accumulatedMs = 0;
          } else {
            animFrameId = requestAnimationFrame(stepSimulation);
          }
        };

        const startSimulation = () => {
          if (animFrameId == null) {
            lastFrameMs = null;
            accumulatedMs = 0;
            animFrameId = requestAnimationFrame(stepSimulation);
          }
        };

        sigma.on('downNode', ({node, event}) => {
          draggedNodeId = node;
          hasDragged = false;
          dragStartPos = {x: event.x, y: event.y};
          sigma.getCamera().enabledPanning = false;
        });

        const mouseCaptor = sigma.getMouseCaptor();
        const handlePointerMove = (e: {x: number; y: number}) => {
          if (!draggedNodeId) return;
          if (dragStartPos) {
            const dx = e.x - dragStartPos.x;
            const dy = e.y - dragStartPos.y;
            if (Math.hypot(dx, dy) > 3) {
              hasDragged = true;
            }
          }
          if (hasDragged) {
            container.style.cursor = 'grabbing';
            const pos = sigma.viewportToGraph(e);
            const p = physicsNodes.get(draggedNodeId);
            if (p) {
              p.vx = (pos.x - p.x) * 0.4;
              p.vy = (pos.y - p.y) * 0.4;
              p.x = pos.x;
              p.y = pos.y;
              startSimulation();
            }
          }
        };

        const handlePointerUp = () => {
          if (draggedNodeId) {
            draggedNodeId = null;
            container.style.cursor = hovered ? 'grab' : 'default';
            sigma.getCamera().enabledPanning = true;
          }
        };

        const handleTouchMove = (e: {touches: {x: number; y: number}[]}) => {
          if (e.touches && e.touches.length > 0) {
            handlePointerMove(e.touches[0]);
          }
        };

        mouseCaptor.on('mousemove', handlePointerMove);
        mouseCaptor.on('mouseup', handlePointerUp);

        const touchCaptor = sigma.getTouchCaptor();
        touchCaptor.on('touchmove', handleTouchMove);
        touchCaptor.on('touchup', handlePointerUp);

        window.addEventListener('mouseup', handlePointerUp);
        window.addEventListener('touchend', handlePointerUp);

        sigma.on('enterNode', ({node}) => {
          hovered = node;
          if (draggedNodeId != null) return;
          container.style.cursor = 'grab';
          if (!focusRef.current.pinned) showNode(node);
        });
        sigma.on('leaveNode', () => {
          hovered = null;
          if (draggedNodeId == null) container.style.cursor = 'default';
        });

        const selectNode = ({node}: {node: string}) => {
          if (hasDragged) return;
          const current = focusRef.current;
          if (current.pinned && current.id === node) showNode(null);
          else showNode(node, true);
        };
        sigma.on('clickNode', selectNode);
        // Sigma also reports two quick clicks on different nodes as a double click.
        sigma.on('doubleClickNode', (event) => {
          event.preventSigmaDefault();
          selectNode(event);
        });
        const reset = () => showNode(null);
        sigma.on('clickStage', reset);
        sigma.on('doubleClickStage', (event) => {
          if (focusRef.current.id == null) return;
          event.preventSigmaDefault();
          reset();
        });

        renderer = {
          kill: () => {
            if (animFrameId != null) {
              cancelAnimationFrame(animFrameId);
            }
            mouseCaptor.off('mousemove', handlePointerMove);
            mouseCaptor.off('mouseup', handlePointerUp);
            touchCaptor.off('touchmove', handleTouchMove);
            touchCaptor.off('touchup', handlePointerUp);
            window.removeEventListener('mouseup', handlePointerUp);
            window.removeEventListener('touchend', handlePointerUp);
            sigma.kill();
          },
          redraw: () => sigma.refresh(),
        };
      },
    );

    // An inactive tab panel gives the container zero width. Start once the panel
    // is shown, and redraw each time it returns. Sigma resizes its canvas only on
    // window resize events, so it would otherwise keep its hidden 1x1 fallback.
    let started = false;
    const observer = new ResizeObserver(() => {
      if (container.clientWidth === 0) {
        return;
      }
      if (started) {
        renderer?.redraw();
      } else {
        started = true;
        start();
      }
    });
    observer.observe(container);

    return () => {
      disposed = true;
      observer.disconnect();
      renderer?.kill();
    };
  }, [colorMode]);

  const activeNode =
    focus.id == null ? null : data.nodes.find((n) => n.id === focus.id);

  return (
    <figure className={styles.figure}>
      <div className={styles.legend}>
        {data.groups.map((g) => (
          <span key={g} className={styles.legendItem}>
            <span
              className={styles.swatch}
              style={{backgroundColor: color(g, colorMode)}}
            />
            {g}
          </span>
        ))}
      </div>
      <div className={styles.canvas}>
        <div ref={containerRef} className={styles.stage} />
        <div ref={labelRef} className={styles.label} data-pinned={focus.pinned} aria-hidden="true">
          {activeNode && `${activeNode.title} (${activeNode.year})`}
        </div>
      </div>
      <figcaption className={styles.caption}>
        {activeNode ? (
          <>
            <strong>{activeNode.title}</strong> ({activeNode.year}), degree{' '}
            {activeNode.degree} in this ego network
          </>
        ) : (
          <>
            Ego network of <em>Attention Is All You Need</em> (133 papers, 393
            citation edges). Positions from <code>cugraph_force_atlas2</code>,
            colors from <code>cugraph_louvain</code>.
          </>
        )}
        <div className={styles.hint}>
          {focus.pinned
            ? 'Pinned. Click another node to switch or the background to reset.'
            : 'Hover to preview. Click to pin. Drag a node to move it. Scroll to zoom.'}
        </div>
      </figcaption>
    </figure>
  );
}

export default function CitationEgoGraph(): React.ReactElement {
  return (
    <BrowserOnly fallback={<div style={{minHeight: 460}} />}>
      {() => <EgoCanvas />}
    </BrowserOnly>
  );
}
