## BREKEM STUDIO 3.7.1

**Dos instaladores. Escoge uno:**

- **Tienes tarjeta NVIDIA (GTX 16, RTX 20 / 30 / 40 / 50): edición GPU.** Descarga
  `BREKEM.STUDIO.3.7.1.GPU.Setup.exe` **y todos los archivos `.bin`** que tienen el mismo
  nombre, en una carpeta vacía. Abre el `.exe`: él solo usa los `.bin`.
- **No tienes NVIDIA: edición normal.** Descarga `BREKEM.STUDIO.3.7.1.Setup.exe`.

### Nuevo en 3.7.1: segunda cámara (opcional)
- **Record → Camera → Second camera**: si tienes otra cámara, escógela ahí y las dos graban
  cada toma a la vez, cuadradas igual con tu voz. Viene en **(none)**: con una cámara todo
  sigue igual.
- **El video cambia de ángulo**: mientras una toma canta, el video pasa de una cámara a la
  otra cada 4 segundos. `VIDEO - shots.txt` dice qué cámara sale en cada parte.
- **Si la segunda cámara no prende o falla, sigue grabando con una**, sin mensajes de error.

### Nuevo en 3.7: la cámara graba tus tomas y te da el video
- **Record → Camera → [X] Film the takes**: mientras grabas cada toma, la cámara también
  graba (`take_NN.video.mkv` al lado de la toma). Escoge la cámara en la lista; la app se
  acuerda de ella.
- **Video a tiempo con tu voz**: si la cámara puede grabar también el sonido de tu micrófono,
  la app compara ese sonido con la toma y cuadra la imagen exacta. Si no, usa el reloj de la
  computadora (queda a 1-3 cuadros).
- **Sabe cuándo estás cantando**: en cada toma busca dónde hay voz.
- **VIDEO.mp4 solo**: al darle **Mix and master** sale también `VIDEO.mp4` (1920x1080, 30 fps)
  con el MASTER. Enseña la toma que está cantando en cada momento; si varias tomas cantan la
  misma parte, cambia de toma cada 6 segundos; donde nadie canta se queda en la última
  imagen. Siempre es el mismo video simple; editarlo más es decisión tuya.
- **Make video**: haz el video cuando quieras. Usa el MASTER si ya está en la carpeta de
  salida; si no, el beat + las tomas seleccionadas.
- `VIDEO - shots.txt` dice qué toma sale en cada parte, por si lo quieres editar en CapCut.
- Cambiar el nombre o borrar una toma también cambia o borra su video.

### Nuevo en 3.6: solo la voz, combinar takes y un maximizer que realza lo bonito
- **Clean voice** (Extra, marcado por defecto): en la voz queda solo la voz. Quita el beat
  que se filtra de los audífonos al micrófono, el zumbido eléctrico (50/60 Hz), los clics
  de boca y el ruido entre frases (con una puerta suave que no corta los finales de palabra).
  En la voz separada de una canción quita zumbido y clics.
- **Record → Clean take**: limpia una toma y la deja al lado (`take_NN_clean.wav`) para
  escucharla antes de masterizar.
- **Record → Combine takes**: graba la canción por partes (los coros en una take, los
  versos en otra, o tú y tu feat cada uno en la suya), selecciona 2 o 3 takes con Ctrl+clic
  y se juntan solas: cada una limpia, al mismo volumen y en su lugar del beat. Donde dos
  takes cantan lo mismo: dejar las dos (dúo / doble) o quedarse con la más nueva.
- **Record → Name take...**: ponle nombre a una toma (`take_02_pana`).
- **Beauty maximizer** (Extra, con cantidad 10-100 %): baja las resonancias ásperas solo
  mientras suenan, realza las notas que quedan tapadas sin cambiar la ecualización de la
  canción, y sube el cuerpo entre golpes para que el limitador aplaste menos la batería.
- **Todas las pestañas tienen scroll** (barra y rueda del mouse) y la consola es más baja.
- **Lote más seguro**: si una canción se queda sin memoria (el master y la separación de
  la siguiente a la vez), espera a que termine la separación y la reintenta. Si vuelve a
  fallar sale como FAILED en el resumen; corre el lote otra vez y solo rehace esas.

### Nuevo en 3.5: graba tu voz sobre el beat (pestaña Record)
- **Pestaña Record (la primera)**: escoges el beat, te pones los audífonos y le das a
  **● REC**. Cada toma se guarda (`take_01`, `take_02`...) y la puedes oír con el beat.
- **Voz a tiempo con el beat**: **Calibrate** mide una vez el retraso de tu audífono
  (pegas una copa al micrófono y suenan 6 clics) y cada toma se corre esos milisegundos.
  Hay un ajuste fino de ±60 ms.
- **Start at (m:ss)**: graba solo una parte; la toma queda en su lugar de la canción.
- Medidor de nivel con aviso **CLIP**, volumen del beat y **Hear myself** para oírte.
- Escoge sola los audífonos que van con tu micrófono (por ejemplo los dos del mismo headset).
- **Mix and master the selected take**: separa el beat en stems (Demucs) y lo manda con tu
  toma a *Mix from stems*. Salen MASTER / INSTRUMENTAL / ACAPELLA / APPLE DIGITAL MASTER.
- Si Windows o el programa del headset lo reconecta con la app abierta, lo vuelve a
  encontrar solo (o con **Refresh**).

### Nuevo en 3.4: mucho más rápido, mismo sonido
- **Máster con referencias**: los intentos y la búsqueda del 6/6 son los mismos. Lo que sale
  igual en cada intento (afinación, limpieza de voz, beat, matchering, exciter, INSTRUMENTAL,
  ACAPELLA) se hace **una sola vez** por canción; los demás intentos solo prueban el tono.
- **Más canciones llegan a 6/6**: si la búsqueda normal se atasca en 5/6 porque un ajuste
  llegó a su tope (por ejemplo el aire a -8 dB), sigue con un rango más amplio y hasta 6
  intentos más. Las canciones que ya llegaban a 6/6 salen exactamente igual.
- **Matchering**: las referencias se procesan **todas a la vez**, una por núcleo del CPU.
- **Lote**: mientras una canción se masteriza en el CPU, la tarjeta NVIDIA ya va **separando
  la próxima**.
- **Estilos de máster**: varios a la vez (uno por cada dos hilos del CPU).
- FLAC y MP3 se codifican a la vez.
- **Continuar donde te quedaste** (Lote, Distribuir carpeta, Estilos carpeta): las canciones
  que ya están terminadas en la carpeta de salida se **saltan**. Las que quedaron a medias se
  hacen otra vez. Para rehacer una canción, borra su carpeta.

Todo viene dentro del instalador y funciona sin internet: Python y todas las librerías,
FFmpeg, Praat y todos los modelos de IA (Demucs `htdemucs_ft`, `htdemucs_6s` y `htdemucs`,
DeepFilterNet3).

### Nuevo en 3.3: usa tu tarjeta NVIDIA (CUDA)
- La edición GPU corre la **separación de stems (Demucs)** y la **limpieza de voz
  (DeepFilterNet)** en la tarjeta. Es la parte lenta: en el CPU tarda minutos por canción.
- En RTX 30 / 40 / 50 usa los **tensor cores** (TF32). No usa fp16, así que los stems
  salen con la misma calidad que en el CPU.
- Al abrir, el log dice qué tarjeta encontró y qué corre en ella, por ejemplo
  `GPU: NVIDIA GeForce RTX 4070 (12 GB, CUDA 12.8) - AI separation + vocal cleaning run on it`.
- Si la tarjeta no sirve (driver viejo, tarjeta muy vieja) o se queda sin memoria,
  todo sigue en el CPU, como antes, sin fallar.
- Necesita un **driver NVIDIA reciente** (2025 o más nuevo).

### Nuevo en 3.2: Exciter
- Marca **[X] Exciter** en Extras (en todas las pestañas). Crea **armónicos nuevos** a partir
  de la música misma, como un Aphex Aural Exciter arriba y un MaxxBass abajo, en vez de
  solo subir el EQ (que también sube el soplido):
  - **Agudos**: brillo y *air* (cerca de +1.3 dB arriba de 5 kHz). Se aguanta solo en las
    "S", así que no pone la voz áspera.
  - **Bajo**: armónicos del sub (70-200 Hz) para que el bajo **se oiga en celulares, laptops
    y audífonos** que no tocan el sub. Funciona hasta con un 808 limpio. No toca la zona
    del "mud" (250 Hz para arriba).
  - Solo suena donde hay música: el soplido en los silencios y en el final no sube.
- Va en MASTER, INSTRUMENTAL y todos los estilos, antes del guardián y del limitador: el
  volumen final es el mismo. La ACAPELLA no se toca.

### Arreglo en 3.1.2
- **Instalado en Program Files**: el MASTER con referencias fallaba con
  `PermissionError ... track_v2.log` porque el motor guardaba su registro dentro de la
  carpeta del programa, y Windows no deja escribir ahí sin ser administrador. Ahora todos los
  registros van a `%LOCALAPPDATA%\BrekemStudio\logs` y funciona esté donde esté instalado.
- Si un máster con referencias no sale, el log ahora lo dice claro (`!! ERROR`).
- **Referencias con símbolos** (`⧹`) o acentos: el programa instalado todavía se caía con
  `UnicodeEncodeError` al mostrar la comparación con las referencias (el arreglo de la 3.1.1
  solo funcionaba desde el código fuente). Ahora el propio programa escribe en UTF-8.

- **Volumen con referencias fuertes**: el MASTER siempre salía a -9.3 LUFS, así que con
  referencias más fuertes (reggaetón/pop a -8 o -7) fallaba el punto *loudness* y el
  programa no tenía cómo corregirlo. Ahora el volumen sigue a la referencia más suave
  (nunca más bajo que -9.3 ni más fuerte que -7.0, para no aplastarlo).

### Arreglos en 3.1.1
- **Masters con referencias**: el guardián de bandas ya no pelea con las referencias. Con
  referencias solo controla los picos y el tono lo deciden las referencias, así que el
  *air* y los graves por fin llegan al objetivo (antes un corte de -8 dB de air rebotaba).
- **Nombres con símbolos raros** (por ejemplo `⧹` en una referencia) ya no rompen la
  comparación con las referencias ni el veredicto x/6.
- **ACAPELLA suave** ahora llega a su volumen objetivo (-12 LUFS).

### 3.1: pestaña "Styles & Tune"
- Cualquier audio (archivo o carpeta) → **solo** lo que marques con [X]: los estilos de
  máster que quieras (Clarity, Punch, Espacial…) y/o la afinación natural.
- Con la afinación marcada saca **TUNED MIX.wav** (la canción con la voz afinada, nada más
  cambiado) y **ACAPELLA TUNED.wav**. Sin MASTER / INSTRUMENTAL / APPLE.

### 3.0: afinación natural (auto-tune sin robot)
- Marca **[X] Natural pitch correction** en Extras (en todas las pestañas).
- Lee la **tonalidad del beat** y mueve **cada nota completa** a la nota correcta: el
  centro de la nota queda afinado y se conservan **tu vibrato, tus deslices y tus
  subidas** dentro de la nota. Así suena natural, no robótico.
- Cambia el tono **sin cambiar el timbre** de la voz (PSOLA de Praat): nada de voz de
  ardilla ni metálica.
- Solo afina donde hay voz; el beat que se cuela en la pista de voz no se toca.
- En *Mix from stems* afina tu voz grabada a la tonalidad del beat.

### De la 2.0 (sigue todo)
- Separación en todos los stems (4 o 6), mezcla por partes.
- Final de las canciones arreglado (sin interferencia, sin sube y baja).
- 8 estilos de máster con su [X] y `COMPARE.html`.
- Bajo centrado y seco [X], guardián de bandas [X].
- 100% offline.

### Requisitos
Windows 10/11 de 64 bits. Unos 5 GB libres. La primera canción tarda más (prepara los modelos).
