// Al hacer clic en el ícono de la extensión se abre la app en una pestaña nueva.
// Se usa una pestaña y no un popup porque la pestaña puede pedir permiso de cámara y no se cierra al perder el foco.
chrome.action.onClicked.addListener(() => {
  chrome.tabs.create({ url: chrome.runtime.getURL("app.html") });
});
