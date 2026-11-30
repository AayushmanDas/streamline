const { app, BrowserWindow, net, protocol } = require('electron');
const path = require('node:path');
const { pathToFileURL } = require('node:url');

// Force dual-GPU laptops to pick the dedicated/strongest GPU automatically.
app.commandLine.appendSwitch('force_high_performance_gpu');
app.commandLine.appendSwitch('enable-webgl');

protocol.registerSchemesAsPrivileged([
  {
    scheme: 'app',
    privileges: {
      standard: true,
      secure: true,
      supportFetchAPI: true,
      corsEnabled: true,
    },
  },
]);

const DIST_DIR = path.resolve(__dirname, '..', 'dist');

function resolveDistPath(requestUrl) {
  const url = new URL(requestUrl);
  let relPath = decodeURIComponent(url.pathname);
  if (relPath === '/' || relPath === '') {
    relPath = '/index.html';
  }
  const cleanRel = relPath.replace(/^\/+/, '');
  const targetPath = path.resolve(DIST_DIR, cleanRel);
  const relativeToDist = path.relative(DIST_DIR, targetPath);

  if (relativeToDist.startsWith('..') || path.isAbsolute(relativeToDist)) {
    return null;
  }
  return targetPath;
}

function createWindow() {
  const mainWindow = new BrowserWindow({
    title: 'Streamline',
    icon: path.join(__dirname, '..', 'build', 'icon.png'),
    width: 1360,
    height: 860,
    minWidth: 960,
    minHeight: 640,
    backgroundColor: '#0d1015',
    autoHideMenuBar: true,
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  mainWindow.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));

  const devServerUrl = !app.isPackaged ? process.env.VITE_DEV_SERVER_URL : undefined;
  if (devServerUrl) {
    mainWindow.loadURL(devServerUrl);
  } else {
    mainWindow.loadURL('app://bundle/index.html');
  }
}

app.whenReady().then(() => {
  protocol.handle('app', async (request) => {
    const targetPath = resolveDistPath(request.url);
    if (!targetPath) {
      return new Response('Forbidden', { status: 403 });
    }

    let response;
    try {
      response = await net.fetch(pathToFileURL(targetPath).toString());
    } catch {
      return new Response('Not Found', { status: 404 });
    }

    if (targetPath.toLowerCase().endsWith('.wasm')) {
      const contentType = response.headers.get('content-type') || '';
      if (!contentType.includes('application/wasm')) {
        const headers = new Headers(response.headers);
        headers.set('content-type', 'application/wasm');
        return new Response(response.body, {
          status: response.status,
          statusText: response.statusText,
          headers,
        });
      }
    }

    return response;
  });

  createWindow();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});
