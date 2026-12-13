const COLORS = {C:"#445470", H:"#d6dce7", O:"#b84b37", N:"#375cba", F:"#28836b"};
const RADII = {C:17, H:9, O:17, N:17, F:16};

export function bindViewer(api, tokenIsCurrent) {
  const form = document.querySelector("#geometry-form");
  const canvas = document.querySelector("#molecule-canvas");
  const status = document.querySelector("#geometry-status");
  const context = canvas.getContext("2d");
  let data, pitch = -.24, yaw = -.4, last;

  function paint() {
    const {width, height} = canvas;
    context.clearRect(0, 0, width, height);
    if (!data) return;
    const origin = [0, 1, 2].map(i => data.atoms.reduce((sum, atom) => sum + atom.position[i], 0) / data.atoms.length);
    const extent = Math.max(1, ...data.atoms.map(atom => Math.hypot(...atom.position.map((n,i)=>n-origin[i]))));
    const scale = Math.min(width, height) * .36 / extent;
    const coords = data.atoms.map(({position,element}) => {
      const [x,y,z] = position.map((n,i)=>n-origin[i]);
      const a = x*Math.cos(yaw)+z*Math.sin(yaw);
      const b = z*Math.cos(yaw)-x*Math.sin(yaw);
      const c = y*Math.cos(pitch)-b*Math.sin(pitch);
      const depth = y*Math.sin(pitch)+b*Math.cos(pitch);
      const perspective = 1 + .17*depth/extent;
      return {x:width/2+a*scale*perspective, y:height/2-c*scale*perspective,
        depth, radius:RADII[element]*perspective, element};
    });
    const paintOrder = [
      ...coords.map(atom=>({depth:atom.depth, atom})),
      ...data.bonds.map(([from,to])=>({depth:(coords[from].depth+coords[to].depth)/2, pair:[coords[from],coords[to]]})),
    ].sort((a,b)=>a.depth-b.depth);
    for (const {atom,pair} of paintOrder) {
      context.beginPath();
      if (pair) {
        const [a,b] = pair;
        context.moveTo(a.x,a.y);
        context.lineTo(b.x,b.y);
        context.lineWidth = 5.5;
        context.lineCap = "round";
        context.strokeStyle = "#8390a9";
        context.stroke();
      } else {
        const highlight = context.createRadialGradient(atom.x-atom.radius*.28, atom.y-atom.radius*.28,
          1, atom.x, atom.y, atom.radius);
        highlight.addColorStop(0,"#ffffff");
        highlight.addColorStop(.40,COLORS[atom.element]);
        highlight.addColorStop(1,COLORS[atom.element]);
        context.arc(atom.x,atom.y,atom.radius,0,Math.PI*2);
        context.fillStyle = highlight;
        context.fill();
      }
    }
  }

  canvas.onpointerdown = event => {
    last = [event.clientX,event.clientY];
    canvas.setPointerCapture(event.pointerId);
  };
  canvas.onpointermove = event => {
    if (!last) return;
    yaw += (event.clientX-last[0])*.012;
    pitch += (event.clientY-last[1])*.012;
    last = [event.clientX,event.clientY];
    paint();
  };
  canvas.onpointerup = canvas.onpointercancel = canvas.onlostpointercapture = () => { last = null; };
  canvas.onkeydown = event => {
    const rotations = {ArrowLeft:[-.16,0],ArrowRight:[.16,0],ArrowUp:[0,-.16],ArrowDown:[0,.16]};
    if (!(event.key in rotations)) return;
    const [x,y] = rotations[event.key];
    event.preventDefault();
    yaw += x; pitch += y; paint();
  };
  document.querySelector("#geometry-reset").onclick = () => { pitch = -.24; yaw = -.4; paint(); };
  form.onsubmit = async event => {
    event.preventDefault();
    const button = form.querySelector('button[type="submit"]');
    button.disabled = true;
    status.textContent = "Generating conformer…";
    try {
      const result = await api("structure?smiles=" + encodeURIComponent(form.elements.smiles.value.trim()));
      if (!tokenIsCurrent()) return;
      data = result;
      canvas.setAttribute("aria-label","Rotatable 3D model of " + result.formula + " with " + result.atoms.length + " atoms");
      status.textContent = result.formula + " · " + result.atoms.length + " atoms · " + result.bonds.length + " bonds";
      paint();
    } catch (error) {
      if (!tokenIsCurrent()) return;
      data = null;
      canvas.setAttribute("aria-label","Molecule viewer");
      paint();
      status.textContent = error.message;
    } finally { button.disabled = false; }
  };
  form.requestSubmit();
}
