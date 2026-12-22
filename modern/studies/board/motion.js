// Reveal the measured endpoints only. Motion follows the rank paths, not training time.
function rankAnimation(svg) {
  const find = selector => svg.querySelector(selector);
  const path = find('#flight'), tip = find('#tip');
  const length = path.getTotalLength();
  const end = path.getPointAtLength(length);
  const middle = find('#bounded-cards'), final = find('#ema-cards');
  const trails = Array.from(svg.querySelectorAll('.trail'));
  const clamp = p => Math.min(1, Math.max(0,p));
  const ease = p => p*p*(3-2*p);
  const tween = (t, start, duration) => ease(clamp((t-start)/duration));
  const opacity = (el, amount) => { el.style.opacity = amount; };
  // Stop at the intermediate stage before extending the arrow to the EMA score.
  const stop = 1 - (end.x - 690) / length;
  const draw = t => {
    const climb = tween(t, .55, 1.75), settle = tween(t, 2.72, .92);
    const distance = length * (stop * climb + (1-stop)*settle);
    const pt = path.getPointAtLength(distance);
    const prev = path.getPointAtLength(Math.max(0, distance-2));
    const angle = Math.atan2(pt.y-prev.y, pt.x-prev.x)*180/Math.PI;
    path.style.strokeDasharray = distance + ' ' + (length+1);
    tip.setAttribute('transform', 'translate('+pt.x+' '+pt.y+') rotate('+angle+') translate(23 0)');
    opacity(tip,tween(t,.55,.28));
    opacity(middle,.11+.89*tween(t,1.93,.37));
    opacity(final,.10+.90*tween(t,3.17,.47));
    for (const line of trails) opacity(line,.22+.78*tween(t,.55,2.55));
    const winner = final.querySelector('.row-soft-arc');
    const pulse = 1+.047*Math.sin(Math.PI*clamp((t-3.45)/.52));
    winner.setAttribute('transform', 'translate(1068 '+end.y+') scale('+pulse+') translate(-1068 '+(-end.y)+')');
  };
  return draw;
}
{
  const draw = rankAnimation(document.querySelector('#rise svg'));
  let frame;
  function play(){
    cancelAnimationFrame(frame);
    const start=performance.now();
    function tick(now){
      const t=(now-start)/1000;
      draw(t);
      if(t<4) frame=requestAnimationFrame(tick);
    }
    frame=requestAnimationFrame(tick);
  }
  document.querySelector('#replay').addEventListener('click',play);
  if(!matchMedia('(prefers-reduced-motion: reduce)').matches) play();
}
