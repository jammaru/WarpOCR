import { existsSync, readdirSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { chromium, type Browser } from 'playwright-core';

function findCachedChromium(): string | undefined {
  const cacheRoot = join(homedir(), '.cache', 'ms-playwright');
  if (!existsSync(cacheRoot)) return undefined;
  const dirs = readdirSync(cacheRoot)
    .filter((d) => /^chromium-\d+$/.test(d))
    .sort()
    .reverse();
  for (const dir of dirs) {
    const candidates = [
      join(cacheRoot, dir, 'chrome-linux', 'chrome'),
      join(cacheRoot, dir, 'chrome-linux64', 'chrome'),
    ];
    for (const candidate of candidates) {
      if (existsSync(candidate)) return candidate;
    }
  }
  return undefined;
}

export async function launchWebGpuBrowser(): Promise<Browser> {
  const executablePath = findCachedChromium();
  const linuxGpuArgs =
    process.platform === 'linux'
      ? [
          '--enable-unsafe-webgpu',
          '--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan',
          '--enable-dawn-features=vulkan_enable_f16_on_nvidia',
          '--ignore-gpu-blocklist',
        ]
      : [];

  return chromium.launch({
    ...(executablePath ? { executablePath } : {}),
    headless: false,
    args: ['--no-sandbox', '--disable-dev-shm-usage', ...linuxGpuArgs],
  });
}
