'use strict';
const $=s=>document.querySelector(s);
const field=$('#prompt'), box=$('#dialog'), menu=$('#menu'), scroller=$('#scroll');
const icons={
 panel:'M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2M9 4v16',
 plus:'M5 12h14M12 5v14',close:'M6 6l12 12M18 6 6 18',
 search:'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0ZM16 16l5 5',
 grid:'M5 3.5h4q1 0 1 1V9q0 1-1 1H5q-1 0-1-1V4.5q0-1 1-1ZM15 3.5h4q1 0 1 1V9q0 1-1 1h-4q-1 0-1-1V4.5q0-1 1-1ZM5 14h4q1 0 1 1v4.5q0 1-1 1H5q-1 0-1-1V15q0-1 1-1ZM15 14h4q1 0 1 1v4.5q0 1-1 1h-4q-1 0-1-1V15q0-1 1-1Z',
 user:'M16 8a4 4 0 1 1-8 0 4 4 0 0 1 8 0ZM5 20a7 6 0 0 1 14 0',
 gear:'M10 3l.6-1h2.8L15 5l2 .9 3-.1 1.6 2.8-1.6 2.6v2l1.5 2.3-1.7 2.8-3.1-.1-1.9 1-1.3 2.8h-3l-1.4-2.8-2-1-3 .1-1.7-2.8L4 13v-2L2.4 8.5l1.7-2.8 3 .1 2-1ZM15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 0 1 7 0Z',
 down:'m6 9 6 6 6-6',download:'M12 3v12m-5-5 5 5 5-5M4 16v3q0 2 2 2h12q2 0 2-2v-3',
 temp:'M12 3a9 9 0 0 1 8.5 6M21 12v1m-1 3-.7 1m-2.5 2.4-1.6.9M12 21H9l-5 1 1.1-4M3.3 14.5 3 12m.6-3.3 1-1.9m2.8-2.4 1.5-.8',
 moon:'M20.7 14A9 9 0 0 1 10 3.3 9 9 0 1 0 20.7 14Z',
 sun:'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0ZM12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5',
 sliders:'M3 7h3m5 0h10M3 17h10m5 0h3M11 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0ZM18 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0Z',
 mic:'M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1-6 0ZM5 11v1a7 7 0 0 0 14 0v-1M12 19v3',
 send:'M21 3 3 10.3l7 3.5L13.5 21 21 3ZM10 13.8 21 3',
 stop:'M6 6h12v12H6z', chat:'M21 11.6a8.8 8.8 0 0 1-9 8.7q-2.3 0-4-.8L3.2 21l1.4-4.7A8.3 8.3 0 0 1 3 11.5a9 8.5 0 0 1 18 0Z',
 pen:'m15 5 4 4M4 16 17 3q1-1 2 0l2 2q1 1 0 2L8 20l-5 1Z',
 code:'m7 6-5 6 5 6M17 6l5 6-5 6M14 4l-4 16',
 lamp:'M9 17c0-3-4-4-4-8a7 7 0 1 1 14 0c0 4-4 5-4 8ZM10 21h4',
 file:'M14 3H6q-2 0-2 2v14q0 2 2 2h12q2 0 2-2V9ZM14 3v6h6M8 13h8m-8 4h5',
 more:'M5 12h.2M12 12h.2M19 12h.2',
 pin:'m10 3 10 10M12 5l-6 6-3 1 9 9 1-3 6-6M8 16l-5 5',
 copy:'M10 8h9q2 0 2 2v9q0 2-2 2h-9q-2 0-2-2v-9q0-2 2-2ZM4 16q-1 0-1-2V5q0-2 2-2h9q2 0 2 2',
 refresh:'M20 6v5h-5M4 18v-5h5m11-3a8 8 0 0 0-14-3m-2 7a8 8 0 0 0 14 3',
 trash:'M3 6h18M9 6V3h6v3m-9 0 1 15h10l1-15M10 10v7m4-7v7',
 chip:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
 sparkle:'m10 3 2.6 6.5L19 12l-6.4 2.6L10 21l-2.6-6.4L1 12l6.4-2.5ZM19 2v6m-3-3h6',
 folder:'M3 8V5q0-1 1-1h6l2 3h8q1 0 1 1v11H3Z'
};
const icon=k=>'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+icons[k]+'"'+(k==='more'?' style="stroke-width:3"':k==='stop'?' style="fill:currentColor"':'')+'/></svg>';
const esc=s=>String(s).replace(/[&<>"']/g,x=>'&#'+x.charCodeAt(0)+';');
const ib=(cmd,i,label,idx='')=>'<button type="button" class="icon" title="'+esc(label)+'" aria-label="'+esc(label)+'" data-act="'+cmd+'" data-id="'+idx+'">'+icon(i)+'</button>';
document.querySelectorAll('[data-i]').forEach(x=>x.innerHTML=icon(x.dataset.i));

// A bundle of fine, crossing Bézier curves forms the Auralis sound wave.
function drawWave(){
 const stops=['0:#92defc:0','14:#76cfff:.7','28:#4584ff:1','43:#6b52f5:1','57:#9156fa:1','71:#d376f4:1','84:#f6a0cf:.86','100:#ffbbab:0'];
 let s='<svg viewBox="0 0 780 165" preserveAspectRatio="xMidYMid meet"><defs><linearGradient id="aurora">'+stops.map(a=>{let [p,c,o]=a.split(':');return '<stop offset="'+p+'%" stop-color="'+c+'" stop-opacity="'+o+'"/>'}).join('')+'</linearGradient></defs>';
 function ribbon(count,alpha,weight,fn){
   s+='<g stroke="url(#aurora)" opacity="1" stroke-width="'+weight+'" stroke-linecap="round">';
   for(let j=0;j<count;j++){
    const t=j/(count-1);
    s+='<path stroke-opacity="'+(alpha*(.6+.5*Math.cos(t*6.28)))+'" d="'+fn(t)+'"/>';
   }
   s+='</g>';
 }
 ribbon(56,.65,1.05,t=>'M 15 '+(100-14*t)+' C 141 '+(134-55*t)+' 159 '+(25+73*t)+' 262 '+(69+39*t)+' S 376 '+(192-177*t)+' 477 '+(80-35*t)+' S 607 '+(111+3*t)+' 766 '+(80+13*t));
 ribbon(53,.68,1.05,t=>'M 11 '+(93+9*t)+' C 143 '+(34+40*t)+' 165 '+(166-32*t)+' 259 '+(81+27*t)+' S 370 '+(-4+117*t)+' 458 '+(79+21*t)+' S 583 '+(38+69*t)+' 760 '+(101-2*t));
 ribbon(39,.41,.82,t=>'M 14 '+(77+24*t)+' C 94 118 155 '+(115-107*t)+' 261 '+(92-9*t)+' S 380 '+(6+180*t)+' 482 '+(71+21*t)+' S 609 '+(157-143*t)+' 763 94');
 $('#wave').innerHTML=s+'</svg>';
}
drawWave();
const starters=[
 ['pen','Escribir','#8860eb','Escribe el inicio de un cuento sobre un faro en Galicia.','El faro de Lúa'],
 ['code','Programar','#437df2','Enséñame una función de Python que cuente palabras.','Contar palabras en Python'],
 ['lamp','Generar ideas','#df971c','Dame tres ideas para aprender algo nuevo este fin de semana.','Ideas para el fin de semana'],
 ['file','Resumir','#16a47e','Resume este texto en dos frases.\n\n','Resumir un texto']
];
const samples=[
 ['Cómo aprende una IA','¿Cómo aprende una inteligencia artificial?','Imagina que lees «El sol sale por el…». Es probable que hayas pensado en «este». Un modelo de lenguaje practica una tarea parecida.\n\n1. Lee un fragmento y predice el siguiente token, que puede ser una palabra o parte de ella.\n2. Compara su predicción con el texto original.\n3. Ajusta un poco sus parámetros para reducir el error.\n\nAl repetir este proceso con muchos textos, empieza a reconocer patrones. Para saber si ha aprendido a generalizar, se evalúa con texto que no vio al entrenar.'],
 ['Una historia en Galicia',starters[0][3],'La primera vez que el faro de Sálvora se apagó, Lúa tenía siete años y su padre todavía vivía en la isla. La segunda fue anoche.\n\nDesde la ventana de la cocina contó los segundos de oscuridad. A los doce, cuando la luz debía volver, sonó el teléfono que llevaba veinte años desconectado.\n\n—Lúa, baja al muelle. Y trae la llave.'],
 ['Contar palabras en Python',starters[1][3],'Puedes usar split() para separar el texto por espacios y len() para contar las partes.\n\n~~~python\ndef contar_palabras(texto: str) -> int:\n    return len(texto.split())\n\nprint(contar_palabras("Una tarde en Galicia"))  # 4\n~~~\n\nLa función también admite saltos de línea y varios espacios seguidos. Si le pasas una cadena vacía, devuelve cero.'],
 ['Ideas para el fin de semana',starters[2][3],'1. Fotografía una calle a tres horas distintas. Compara la luz, las sombras y el movimiento.\n\n2. Graba cinco sonidos cotidianos y úsalos para crear un ritmo de treinta segundos.\n\n3. Construye una pequeña web sobre un lugar que te guste. Empieza por una foto, una historia y un mapa.'],
 ['Conoce Auralis','¿Qué es Auralis?','Auralis es un modelo de lenguaje experimental desarrollado en Rust por AuriaLABS. Su primera etapa de entrenamiento en español se llama C1.\n\nC1 tiene 5,4 millones de parámetros y aprende a continuar textos. Todavía puede perder el hilo de una conversación.\n\nEn el selector superior puedes cargar un checkpoint compatible. Las respuestas de la demostración son ejemplos escritos previamente.']
];
const starterText=starters.map(x=>x[3]);
$('#suggestions').innerHTML=starters.map(([i,l,c],j)=>'<button data-act="starter" data-id="'+j+'" style="--tone:'+c+'">'+icon(i)+l+'</button>').join('');
const key='auralis.web.v1';
let saved={};
try{saved=JSON.parse(localStorage.getItem(key))||{}}catch{}
let chats=Array.isArray(saved.chats)?saved.chats:[];
const prefs={theme:'light',name:'',temp:.7,tokens:32,mode:'chat',model:'',compare:[],...saved.prefs};
if(!Array.isArray(prefs.compare))prefs.compare=[];
let current=null,temporary=false,attachment=null,busy=false,engine='demo',local=null,worker=null,weights=null,weightsInfo=null,operation=null,toastTimer,rec;
const mobile=matchMedia('(max-width:780px)');
const id=()=>crypto.randomUUID?.()??Math.random().toString(36).slice(2);
const blank=()=>({id:id(),title:'Nuevo chat',messages:[],time:Date.now()});
function save(){
 try{localStorage.setItem(key,JSON.stringify({chats,prefs}))}
 catch{toast('El navegador no pudo guardar los cambios. Descarga el chat antes de cerrar.')}
}
function toast(msg){
 const el=$('#toast');el.hidden=false;el.textContent=msg;clearTimeout(toastTimer);
 toastTimer=setTimeout(()=>el.hidden=true,4700);
}
function profile(){
 document.documentElement.classList.toggle('dark',prefs.theme==='dark');
 $('#theme').innerHTML=icon(prefs.theme==='dark'?'sun':'moon');
 $('#profileName').textContent=prefs.name||'Mi perfil';
 $('#avatar').innerHTML=prefs.name?esc(prefs.name[0].toUpperCase()):icon('user');
}
const completing=()=>prefs.mode==='complete'&&engine!=='demo';
function updateEngine(){
 const compare=engine==='local'?targets().length-1:0;
 $('#modelName').textContent=engine==='worker'?weightsInfo?.model||'Auralis':engine==='local'&&local?.selected?local.selected:'Auralis';
 $('#mode').textContent={demo:'Demo',local:'Rust local',worker:'Navegador'}[engine]+(completing()?' · Completar':'')+(compare?' · +'+compare:'');
 $('#notice').innerHTML=engine==='demo'?'Modo demo · Respuestas de ejemplo. <button data-act="models">Conectar modelo</button>':
  'Modelo experimental · '+(completing()?'Continúa tu texto':'El contexto es limitado')+'. <button data-act="togglemode">'+(completing()?'Modo conversación':'Modo completar texto')+'</button> · <button data-act="settings">Ajustes</button>';
 field.placeholder=completing()?'Escribe el inicio de un texto para que Auralis lo continúe…':'Escribe un mensaje a Auralis…';
}
// Server models to ask: the selected one first, then those marked to compare.
function targets(){
 if(!local?.selected)return [];
 const names=new Set(local.models.map(m=>m.id));
 return [local.selected,...prefs.compare.filter(x=>x!==local.selected&&names.has(x))];
}
async function refreshModels(){
 const r=await fetch('/api/models',{cache:'no-store'});
 if(!r.ok)throw new Error('El servidor local no respondió.');
 const data=await r.json();
 const names=data.models.map(m=>m.id);
 local={...data,selected:names.includes(prefs.model)?prefs.model:names.includes(local?.selected)?local.selected:data.default};
 return local;
}
const nf=(x,d=0)=>Number(x).toLocaleString('es-ES',{maximumFractionDigits:d,minimumFractionDigits:d});
function describe(m){
 const parts=[];
 if(m.parameter_count)parts.push(nf(m.parameter_count/1e6,1)+' M parám.');
 if(m.n_layer)parts.push(m.n_layer+'×'+m.n_embd+' · ctx '+m.block+' · vocab '+nf(m.vocab));
 if(m.embeddings==='tied')parts.push(m.output_scale?'compartidos y escalados':'compartidos');
 if(m.normalization&&m.normalization!=='layernorm')parts.push(m.normalization);
 if(m.validation_bits_per_char!=null)parts.push(nf(m.validation_bits_per_char,3)+' bpc val.');
 if(m.finished)parts.push('terminado');
 else if(m.total_steps)parts.push('en curso · paso '+nf(m.global_step??m.validation_step??0)+' de '+nf(m.total_steps));
 parts.push('guardado '+new Date(m.modified*1000).toLocaleString('es-ES',{dateStyle:'short',timeStyle:'short'}));
 return parts.join(' · ');
}
function sidebar(){
 let content='';
 for(const [name,items] of [['Fijados',chats.filter(t=>t.pinned)],['Recientes',chats.filter(t=>!t.pinned)]]){
  if(!items.length)continue;
  content+='<h2>'+name+'</h2>'+items.map(t=>'<div class="item '+(t===current?'active':'')+'"><button class="row" data-act="chat" data-id="'+esc(t.id)+'">'+icon(t.pinned?'pin':'chat')+'<span>'+esc(t.title)+'</span></button>'+ib('options','more','Opciones de '+t.title,esc(t.id)).replace('class="icon"','class="icon more"')+'</div>').join('');
 }
 content+='<h2>Ejemplos</h2>'+[0,1,2,3].map(i=>'<div class="item"><button class="row" data-act="example" data-id="'+i+'">'+icon('chat')+'<span>'+samples[i][0]+'</span></button></div>').join('');
 $('#history').innerHTML=content;
}
function makePersistent(){
 if(!current||temporary||!current.messages.length)return;
 current.time=Date.now();chats=[current,...chats.filter(t=>t.id!==current.id)];
 save();sidebar();
}
function rich(s){
 return esc(s).split(/~~~|\x60\x60\x60/).map((part,i)=>i%2?'<pre><code>'+part.replace(/^\w*\n/,'').trimEnd()+'</code></pre>':part).join('');
}
function render(){
 const messages=current?.messages||[];
 const active=!!messages.length;
 document.title=(active?current.title:'Nuevo chat')+' · Auralis';
 $('#greeting').textContent=temporary?'Chat temporal':'¿En qué puedo ayudarte?';
 $('#tempNote').hidden=!temporary;
 $('#temporary').setAttribute('aria-pressed',temporary);
 $('#view').classList.toggle('chat',active);scroller.hidden=!active;$('#export').hidden=!active;
 $('#messages').innerHTML=messages.map((m,i)=>{
  const mine=m.role==='user';
  let actions=ib('copy','copy','Copiar',i);
  if(mine)actions+=ib('edit','pen','Editar como mensaje nuevo',i);
  if(i===messages.length-1)actions+=ib('retry','refresh',mine?'Reintentar':'Regenerar respuesta',i);
  const title=mine?'':'<div class="byline"><img src="favicon.svg" alt="">Auralis <small>'+esc(m.label||'Demo')+(m.meta?' · '+esc(m.meta):'')+'</small></div>';
  const file=m.file?'<div class="attached">'+icon('file')+esc(m.file.name)+'</div>':'';
  return '<article class="msg '+m.role+'">'+title+file+'<div class="bubble" dir="auto">'+(mine?esc(m.content):rich(m.content))+'</div>'+(busy?'':'<div class="actions">'+actions+'</div>')+'</article>';
 }).join('');
 sidebar();
 scroller.scrollTop=scroller.scrollHeight;
}
function editPrompt(text=''){
 field.value=text;resize();field.focus();
}
function resize(){
 field.style.height='auto';field.style.height=field.scrollHeight+'px';
 $('#send').disabled=!busy&&!field.value.trim()&&!attachment;
}
function attach(file){
 attachment=file;
 const el=$('#attachment');
 el.hidden=!file;
 el.innerHTML=file?icon('file')+'<span class="clip">'+esc(file.name)+'</span>'+ib('detach','close','Retirar archivo'):'';
 resize();
}
function closePanel(){document.body.classList.remove('drawer')}
function openChat(chat=null,temp=false){
 if(busy)stop();
 if(rec)rec.abort();
 current=chat;temporary=temp;field.value='';attach(null);closePanel();render();
 if(!mobile.matches)field.focus();
}
function example(n){
 const [title,question,answer]=samples[n];
 openChat({...blank(),title,messages:[{role:'user',content:question},{role:'assistant',content:answer,label:'Ejemplo'}]},temporary);
}
function modelLabel(){return engine==='local'?local?.selected||'Rust local':engine==='worker'?(weightsInfo?.model||'Auralis')+' · Navegador':'Demo'}

function dialog(title,content){
 menu.hidden=true;
 box.innerHTML='<div class="dialogHead"><h2 id="modalTitle">'+esc(title)+'</h2>'+ib('close','close','Cerrar')+'</div>'+content;
 if(!box.open)box.showModal();
 box.querySelector('input:not([type=range])')?.focus();
}
const button=(act,label,cls='primary')=>'<button class="'+cls+'" data-act="'+act+'">'+label+'</button>';
const option=(act,ic,label,desc,sel=false)=>'<button class="option'+(sel?' current':'')+'" data-act="'+act+'">'+icon(ic)+'<span><b>'+esc(label)+'</b><small>'+esc(desc)+'</small></span></button>';
async function models(){
 if(local){try{await refreshModels()}catch(e){toast(e.message)}}
 const compare=new Set(prefs.compare);
 const list=local?.models.length?'<h3>Modelos en este equipo</h3><p class="hint">Pulsa un modelo para usarlo. Marca ⇆ en otros para recibir también su respuesta y compararlos.</p>'+
  local.models.map((m,i)=>'<div class="pick">'+option('pick','folder',m.id,describe(m),engine==='local'&&local.selected===m.id).replace('data-act="pick"','data-act="pick" data-id="'+i+'"')+
   (m.id===local.selected?'':'<button type="button" class="icon compare'+(compare.has(m.id)?' on':'')+'" data-act="compare" data-id="'+i+'" aria-pressed="'+compare.has(m.id)+'" title="Comparar con el modelo elegido" aria-label="Comparar '+esc(m.id)+'">⇆</button>')+'</div>').join('')+
  button('refresh','Actualizar lista','secondary'):
  local?'<p>El servidor no encuentra checkpoints todavía. Aparecerán aquí cuando el entrenamiento guarde el primero.</p>'+button('refresh','Actualizar lista','secondary'):
  option('connect','folder','Usar el servidor local de Rust','Instrucciones para ejecutar la interfaz en tu equipo.');
 dialog('Modelo',
 option('demo','sparkle','Demostración','Ejemplos guiados y resumen de texto en tu navegador.',engine==='demo')+
 option('load','chip','Cargar un checkpoint en el navegador','Selecciona el .bin y, si lo tiene, su .architecture. Arquitecturas densas con posiciones aprendidas.',engine==='worker')+
 list+
 '<p>Los modelos de Auralis continúan texto y pueden perder el hilo. En el navegador los pesos se leen en memoria y se liberan al cerrar la pestaña.</p>');
}
function settings(){
 dialog('Ajustes', '<label for="username">Nombre en este dispositivo</label><input id="username" maxlength="30" value="'+esc(prefs.name)+'" placeholder="Mi perfil">'+
 '<label for="temp">Temperatura · <span id="tv">'+prefs.temp+'</span></label><input id="temp" type="range" min="0" max="2" step=".1" value="'+prefs.temp+'">'+
 '<label for="length">Tokens por respuesta · <span id="lv">'+prefs.tokens+'</span></label><input id="length" type="range" min="8" max="256" step="8" value="'+prefs.tokens+'">'+
 '<label for="genmode">Modo</label><select id="genmode"><option value="chat"'+(prefs.mode==='chat'?' selected':'')+'>Conversación (Usuario: / Auralis:)</option><option value="complete"'+(prefs.mode==='complete'?' selected':'')+'>Completar texto</option></select>'+
 '<small>Estos dos ajustes se aplican al modelo real. Una temperatura baja hace más predecible la respuesta.</small><p>El historial y los adjuntos se guardan en este navegador. Activa el chat temporal para conversar sin guardarlos.</p>'+
 '<div class="buttons">'+button('clear','Borrar historial','secondary danger')+button('save','Guardar')+'</div>');
 $('#temp').oninput=e=>$('#tv').textContent=e.target.value;
 $('#length').oninput=e=>$('#lv').textContent=e.target.value;
}
function findChats(){
 dialog('Buscar chats','<input id="query" type="search" aria-label="Buscar" placeholder="Buscar por título o contenido…"><div id="results"></div>');
 const filter=()=>{
  const norm=s=>s.toLowerCase().normalize('NFD').replace(/\p{M}/gu,'');
  const q=norm($('#query').value.trim());
  let matches=chats.filter(t=>norm(t.title).includes(q)||t.messages.some(m=>norm(m.content).includes(q)));
  $('#results').innerHTML=matches.map(t=>'<button class="result" data-act="chat" data-id="'+esc(t.id)+'">'+icon('chat')+'<span>'+esc(t.title)+'</span></button>').join('')||'<p>'+(chats.length?'No hay coincidencias.':'Tus conversaciones aparecerán aquí.')+'</p>';
 };
 $('#query').oninput=filter;filter();
}
function library(){
 dialog('Biblioteca de ideas','<p>Elige un inicio y adáptalo antes de enviar.</p>'+starters.map(([ic,l,,prompt],n)=>option('choose'+n,ic,l,prompt)).join('')+option('choose4','sparkle','Explorar Auralis',samples[4][1]));
}
let target;
function popup(el,items){
 menu.innerHTML=items.map(([a,ic,l])=>'<button data-act="'+a+'" class="'+(a==='remove'?'danger':'')+'">'+icon(ic)+esc(l)+'</button>').join('');
 menu.hidden=false;
 const r=el.getBoundingClientRect();
 menu.style.left=Math.min(innerWidth-menu.offsetWidth-10,Math.max(10,r.left-6))+'px';
 menu.style.top=Math.max(8,r.bottom+menu.offsetHeight+12>innerHeight?r.top-menu.offsetHeight-6:r.bottom+5)+'px';
 menu.querySelector('button').focus();
}
function exportChat(chat){
 const text=chat.messages.map(m=>'## '+(m.role==='user'?'Tú':'Auralis · '+m.label)+'\n\n'+m.content+(m.file?'\n\n'+m.file.name+'\n'+m.file.text:'')).join('\n\n');
 const link=document.createElement('a');
 link.download='Auralis-'+chat.title.replace(/[^\p{L}\d-]+/gu,'-').slice(0,55)+'.md';
 link.href=URL.createObjectURL(new Blob(['# '+chat.title+'\n\n'+text],{type:'text/markdown;charset=utf-8'}));
 link.click();setTimeout(()=>URL.revokeObjectURL(link.href),4000);
}
function summarize(text){
 const parts=text.trim().match(/[^.!?\n]+[.!?]?/g)?.map(s=>s.trim()).filter(Boolean)||[];
 if(parts.length<=2)return parts.join(' ');
 const words=s=>s.toLowerCase().match(/[\p{L}]{5,}/gu)||[];
 const counts=new Map();
 for(const w of words(text))counts.set(w,(counts.get(w)||0)+1);
 return parts.map((s,i)=>({s,i,score:words(s).reduce((a,w)=>a+counts.get(w),0)/Math.sqrt(s.length)}))
  .sort((a,b)=>b.score-a.score).slice(0,2).sort((a,b)=>a.i-b.i).map(v=>v.s).join(' ');
}
function demo(message){
 const s=message.content.toLowerCase(), text=message.file?.text||message.content.replace(/^resum(?:e|ir|en)[^\n:]*[:\n]*/i,'').trim();
 if(message.file||/^resum/.test(s)){
  if(!text)return 'Pega el texto después de «Resume:» o adjunta un archivo de texto con el botón +. La demostración seleccionará dos frases representativas.';
  return 'Resumen por extracción\n\n'+summarize(text)+'\n\nTexto original · '+text.split(/\s+/).length+' palabras.';
 }
 if(s.includes('auralis'))return samples[4][2];
 if(/aprende|inteligencia artificial|entrena/.test(s))return samples[0][2];
 if(/faro|cuento|historia/.test(s))return samples[1][2];
 if(/python|contar palabras/.test(s))return samples[2][2];
 if(/fin de semana|tres ideas/.test(s))return samples[3][2];
 if(/^(hola|buenas|hey|qué tal|buen[ao]s?\s)/.test(s))return '¡Hola'+(prefs.name?', '+prefs.name:'')+'! Estás en la demostración de Auralis. Puedes probar un cuento sobre un faro, preguntar cómo aprende una IA o adjuntar un texto para resumirlo.\n\nPara generar respuestas con tus propios pesos, abre el selector de modelo de la parte superior.';
 return 'La demostración solo incluye ejemplos preparados y resúmenes por extracción. Prueba «¿Cómo aprende una IA?» o abre la Biblioteca para elegir un ejemplo.\n\nPara probar tu propio mensaje con Auralis, abre el selector de modelo de la parte superior.';
}
function dispose(){
 if(worker)worker.terminate();
 worker=null;weights=null;
}
function createWorker(file,architecture,name){
 return new Promise((resolve,reject)=>{
  const w=new Worker('auralis-worker.js');
  const bad=msg=>{w.terminate();reject(new Error(msg))};
  w.onerror=()=>bad('Error al iniciar el motor del navegador. Abre la versión web o el servidor local.');
  w.onmessage=({data})=>data.type==='ready'?resolve([w,data]):bad(data.message);
  w.postMessage({type:'load',file,architecture,name});
 });
}
async function loadWeights(files){
 files=[...files];
 const file=files.find(f=>/\.bin$/i.test(f.name))||files.find(f=>!/\.architecture$/i.test(f.name));
 const sidecar=files.find(f=>/\.architecture$/i.test(f.name));
 if(!file||busy)return file||toast('Selecciona el archivo .bin del checkpoint.');
 const title='Cargando el checkpoint';
 dialog(title,'<p>Comprobando '+esc(file.name)+' en la memoria del navegador…</p>');
 try{
  const architecture=sidecar?await sidecar.text():undefined;
  const name=file.name.replace(/\.bin$/i,'')+(file.name==='model.bin'&&sidecar?'':'');
  const [w,info]=await createWorker(file,architecture,name);
  if(!box.open||$('#modalTitle').textContent!==title){w.terminate();return}
  dispose();weights={file,architecture,name};weightsInfo=info;worker=w;engine='worker';updateEngine();box.close();
  toast(name+' · '+nf(info.parameters/1e6,1)+' M parámetros cargados en tu navegador.');
 }catch(e){if(box.open)dialog('No se pudo cargar el checkpoint','<p>'+esc(e.message)+'</p><p>Selecciona el .bin junto con su .architecture (puedes elegir los dos a la vez). El navegador admite atención densa, posiciones aprendidas, LayerNorm o RMSNorm, y embeddings compartidos o no. Para el resto usa el servidor local.</p>'+button('load','Elegir otros archivos'))}
}
const STOPS=['<|fin|>','\nUsuario:','\nSistema:','\nAuralis:'];
function cutReply(t){let e=t.length;for(const s of STOPS){const i=t.indexOf(s);if(i>=0&&i<e)e=i}return t.slice(0,e).trim()}
function workerText(request,onUpdate,signal){
 return new Promise((resolve,reject)=>{
  const done=()=>signal.removeEventListener('abort',cancel);
  const cancel=()=>{worker?.terminate();worker=null;reject(new Error('Cancelado'))};
  signal.addEventListener('abort',cancel,{once:true});
  worker.onerror=()=>{done();worker.terminate();worker=null;reject(new Error('Error en el motor local. Vuelve a intentarlo.'))};
  worker.onmessage=({data})=>{
   if(data.type==='progress')return onUpdate(data.text);
   done();data.type==='done'?resolve(data.text):reject(new Error(data.message));
  };
  worker.postMessage(request);
 });
}
function stop(){operation?.abort();operation=null;busy=false;render();controls()}
function controls(){
 $('#send').innerHTML=icon(busy?'stop':'send');
 $('#send').title=busy?'Detener':'Enviar mensaje';
 $('#send').setAttribute('aria-label',$('#send').title);
 $('.model').disabled=busy;resize();
}
function bubble(label){
 const waiting=document.createElement('article');
 waiting.className='msg assistant';
 waiting.innerHTML='<div class="byline"><img src="favicon.svg" alt="">Auralis <small>'+esc(label)+'</small></div><div class="bubble pending">Generando…</div>';
 $('#messages').append(waiting);
 scroller.scrollTop=scroller.scrollHeight;
 return text=>{
  const el=waiting.lastElementChild;
  const follow=scroller.scrollHeight-scroller.scrollTop-scroller.clientHeight<70;
  el.classList.remove('pending');el.textContent=text;
  if(follow)scroller.scrollTop=scroller.scrollHeight;
 };
}
const full=v=>v.content+(v.file?'\n'+v.file.text:'');
async function respond(){
 const thread=current;
 if(busy||!thread?.messages.length)return;
 const ctrl=new AbortController();operation=ctrl;busy=true;controls();render();
 const m=thread.messages.at(-1), complete=completing();
 // Each model sees only its own earlier answers.
 const history=label=>thread.messages.filter(msg=>msg.role==='user'||msg.label===label).slice(-20).map(v=>({role:v.role,content:full(v).slice(-16000)}));
 const runs=engine==='local'?targets():[modelLabel()];
 try{
  if(engine==='local'&&!runs.length)throw new Error('El servidor no tiene ningún modelo. Actualiza la lista en el selector.');
  for(const label of runs){
   const update=bubble(label), start=performance.now();
   let answer;
   if(engine==='demo'){
    answer=demo(m);
    for(let p=10;p<answer.length;p+=14){
     await new Promise(r=>setTimeout(r,23));if(ctrl.signal.aborted)return;
     update(answer.slice(0,p));
    }
   }else if(engine==='local'){
    const body=complete?{mode:'complete',prompt:full(m).slice(-16000)}:{messages:history(label).slice(-12)};
    const response=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...body,model:label,max_tokens:prefs.tokens,temperature:prefs.temp}),signal:ctrl.signal});
    const data=await response.json();
    if(!response.ok)throw new Error(label+': '+(data.error||'El servidor local no respondió.'));
    answer=data.text;
   }else{
    if(!worker){
     const [w]=await createWorker(weights.file,weights.architecture,weights.name);
     if(ctrl.signal.aborted){w.terminate();return}
     worker=w;
    }
    // El formato de auralis sft (docs/sft.md): cada respuesta acaba en <|fin|>.
    const prompt=complete?full(m):history(label).map(v=>v.role==='user'?'Usuario: '+v.content:'Auralis: '+v.content+'<|fin|>').join('\n')+'\nAuralis: ';
    answer=await workerText({type:'generate',prompt:prompt.slice(-8192),maxTokens:prefs.tokens,temperature:prefs.temp,stop:complete?[]:STOPS},t=>update(complete?t:cutReply(t)),ctrl.signal);
    if(!complete)answer=cutReply(answer);
   }
   if(ctrl.signal.aborted)return;
   if(!answer?.trim())throw new Error(label+': el modelo devolvió texto vacío. Prueba con otra frase.');
   update(answer);
   thread.messages.push({role:'assistant',content:answer,label,meta:engine==='demo'?'':nf((performance.now()-start)/1000,1)+' s'});
   makePersistent();
  }
 }catch(e){if(!ctrl.signal.aborted)toast(e.message||'La generación se interrumpió.')}
 finally{if(operation===ctrl){operation=null;busy=false;controls();render()}}
}
function submit(){
 if(busy){stop();return}
 const text=field.value.trim();
 if(!text&&!attachment)return;
 if(rec)rec.stop();
 if(!current)current=blank();
 if(!current.messages.length)current.title=(text||attachment.name).split('\n')[0].slice(0,60);
 current.messages.push({role:'user',content:text||'Resume el archivo adjunto.',file:attachment});
 field.value='';attach(null);makePersistent();respond();
}
function startPrompt(n){
 const text=n===4?samples[4][1]:starterText[n];
 if(n===3&&field.value.trim())editPrompt(text+field.value);
 else editPrompt(text);
 closePanel();
}
function dictate(){
 if(rec){rec.stop();return}
 const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
 rec=new SR();rec.lang='es-ES';
 rec.onresult=e=>editPrompt((field.value+' '+e.results[0][0].transcript).trim().slice(0,16000));
 rec.onend=()=>{rec=null;$('#mic').classList.remove('listening')};
 rec.onerror=()=>toast('El dictado no está disponible. Comprueba los permisos del micrófono.');
 rec.start();$('#mic').classList.add('listening');
}

async function action(el){
 const cmd=el.dataset.act,k=el.dataset.id;
 if(cmd!=='noop')menu.hidden=true;
 if(cmd!=='noop'&&box.open)box.close();
 if(cmd.startsWith('choose'))return startPrompt(+cmd.slice(-1));
 const t=chats.find(t=>t.id===k);
 switch(cmd){
 case 'panel':if(mobile.matches)document.body.classList.toggle('drawer');else document.body.classList.toggle('closed');break;
 case 'new':openChat();break;
 case 'temp':openChat(null,!temporary);break;
 case 'chat':if(t)openChat(t);break;
 case 'example':example(+k);break;
 case 'theme':prefs.theme=prefs.theme==='dark'?'light':'dark';profile();save();break;
 case 'search':findChats();break;
 case 'prompts':library();break;
 case 'settings':settings();break;
 case 'save':prefs.name=$('#username').value.trim();prefs.temp=+$('#temp').value;prefs.tokens=+$('#length').value;prefs.mode=$('#genmode').value;profile();updateEngine();save();toast('Ajustes guardados');break;
 case 'togglemode':prefs.mode=prefs.mode==='complete'?'chat':'complete';updateEngine();save();toast(prefs.mode==='complete'?'Modo completar texto':'Modo conversación');break;
 case 'pick':{const m=local?.models[+k];if(m){dispose();engine='local';local.selected=prefs.model=m.id;prefs.compare=prefs.compare.filter(x=>x!==m.id);updateEngine();save()}break}
 case 'compare':{const m=local?.models[+k];if(m){prefs.compare=prefs.compare.includes(m.id)?prefs.compare.filter(x=>x!==m.id):[...prefs.compare,m.id];save();updateEngine();await models()}break}
 case 'refresh':await models();break;
 case 'models':if(!busy)models();else toast('Detén la generación antes de cambiar de modelo.');break;
 case 'demo':dispose();engine='demo';updateEngine();break;
 case 'load':$('#weights').click();break;
 case 'connect':
  if(local){dispose();engine='local';updateEngine()}
  else dialog('Servidor en tu equipo','<p>Abre la interfaz desde el servidor local de Auralis para usar el binario de Rust. En la raíz del proyecto, ejecuta este comando con las rutas de tu modelo y tu binario.</p><pre class="command">python web/server.py --bin ./target/release/auralis --runs runs</pre><p>El servidor muestra cada checkpoint de la carpeta, también los que se guarden después. Abre http://127.0.0.1:8765 en el mismo equipo. En Windows, usa auralis.exe.</p>'+button('models','Volver al selector'));break;
 case 'tools':popup(el,[['prompts','grid','Biblioteca de ideas'],['choose3','file','Resumir un texto'],['models','chip','Elegir modelo'],['togglemode','pen',prefs.mode==='complete'?'Modo conversación':'Modo completar texto'],['settings','sliders','Ajustes de generación']]);break;
 case 'starter':startPrompt(+k);break;
 case 'options':target=t;popup(el,[['pin','pin',t.pinned?'Desfijar':'Fijar chat'],['rename','pen','Cambiar nombre'],['download','download','Descargar'],['remove','trash','Eliminar']]);break;
 case 'pin':target.pinned=!target.pinned;save();sidebar();break;
 case 'rename':dialog('Cambiar nombre','<input id="newName" maxlength="70" aria-label="Título" value="'+esc(target.title)+'"><div class="buttons">'+button('close','Cancelar','secondary')+button('renamed','Guardar')+'</div>');$('#newName').select();break;
 case 'renamed':target.title=$('#newName').value.trim()||target.title;save();sidebar();document.title=(current?.title||'Nuevo chat')+' · Auralis';break;
 case 'remove':case 'clear':
  dialog(cmd==='clear'?'¿Borrar todo el historial?':'¿Eliminar este chat?','<p>'+(cmd==='clear'?'Se eliminarán los chats y adjuntos guardados en este navegador.':'Se eliminará «'+esc(target.title)+'» de este navegador.')+'</p><div class="buttons">'+button('close','Cancelar','secondary')+button(cmd==='clear'?'cleared':'removed','Eliminar','primary danger')+'</div>');break;
 case 'cleared':chats=[];openChat();save();break;
 case 'removed':chats=chats.filter(t=>t!==target);if(current===target)openChat();else sidebar();save();break;
 case 'download':exportChat(target);break;
 case 'export':exportChat(current);break;
 case 'copy':
  try{await navigator.clipboard.writeText(current.messages[k].content);toast('Mensaje copiado')}
  catch{toast('Selecciona el texto para copiarlo manualmente.')}break;
 case 'edit':editPrompt(current.messages[k].content);attach(current.messages[k].file);break;
 case 'retry':
  if(!busy){while(current.messages.at(-1)?.role==='assistant')current.messages.pop();respond()}break;
 case 'attach':$('#file').click();break;
 case 'detach':attach(null);break;
 case 'mic':
  if(rec||prefs.dictation)dictate();
  else dialog('Dictado por voz','<p>Tu navegador puede enviar el audio a su proveedor de reconocimiento de voz. Solo se insertará la transcripción en el borrador.</p><div class="buttons">'+button('close','Cancelar','secondary')+button('listen','Activar dictado')+'</div>');break;
 case 'listen':prefs.dictation=true;dictate();break;
 }
}
document.addEventListener('click',e=>{
 const el=e.target.closest('[data-act]');
 if(!e.target.closest('#menu'))menu.hidden=true;
 if(el)action(el).catch(e=>toast(e.message));
 if(e.target===box){
  const r=box.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)box.close();
 }
});
field.addEventListener('input',resize);
field.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&!mobile.matches){e.preventDefault();if(!busy)submit()}});
document.addEventListener('keydown',e=>{
 if(e.key==='Escape'){menu.hidden=true;closePanel()}
 if(box.open){if(e.key==='Enter'&&e.target.id==='newName')box.querySelector('[data-act=renamed]').click();return}
 if(e.ctrlKey||e.metaKey){
  if(e.key.toLowerCase()==='k'){e.preventDefault();findChats()}
  if(e.key.toLowerCase()==='o'){e.preventDefault();openChat()}
 }
});
$('#form').onsubmit=e=>{e.preventDefault();submit()};
$('#weights').onchange=e=>{const f=[...e.target.files];e.target.value='';loadWeights(f)};
$('#file').onchange=async e=>{
 const f=e.target.files[0];e.target.value='';
 if(!f)return;
 if(f.size>48000||!/\.(txt|md|csv|json|log)$/i.test(f.name))return toast('Adjunta un TXT, MD, JSON, CSV o LOG de menos de 48 KB.');
 try{
  const text=await f.text();
  if(!text.trim()||text.length>14000||text.includes('\0'))return toast('El archivo debe contener entre 1 y 14 000 caracteres de texto.');
  attach({name:f.name,text});field.focus();
 }catch{toast('No se pudo leer el archivo.')}
};
$('#mic').hidden=!(window.SpeechRecognition||window.webkitSpeechRecognition);
mobile.onchange=()=>{document.body.classList.remove('drawer','closed');resize()};
window.addEventListener('resize',()=>{menu.hidden=true;resize()});
profile();updateEngine();render();resize();
if(['127.0.0.1','localhost'].includes(location.hostname)){
 fetch('/api/status',{cache:'no-store'}).then(r=>r.ok?r.json():null).then(data=>{
  if(!data)return;
  return refreshModels().then(()=>{if(local.models.length&&!current&&!busy&&engine==='demo'){engine='local';updateEngine()}});
 }).catch(()=>{});
}
