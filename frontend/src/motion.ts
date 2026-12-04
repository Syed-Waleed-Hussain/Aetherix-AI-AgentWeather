import { useSyncExternalStore, type RefObject } from 'react'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'
import { useGSAP } from '@gsap/react'

gsap.registerPlugin(ScrollTrigger, useGSAP)

const query = '(prefers-reduced-motion: reduce)'
function subscribe(change: () => void) {
  const media = window.matchMedia(query)
  media.addEventListener('change', change)
  return () => media.removeEventListener('change', change)
}
export function useReducedMotion() {
  return useSyncExternalStore(subscribe, () => window.matchMedia(query).matches, () => true)
}

export function useRouteMotion(scope: RefObject<HTMLElement | null>, route: string) {
  const reduced = useReducedMotion()
  useGSAP(() => {
    if (reduced) return
    const root = scope.current
    if (root) {
      gsap.fromTo(root, { opacity: 0, y: 10 }, { opacity: 1, y: 0, duration: .42, ease: 'power2.out', clearProps: 'opacity,transform' })
    }
    gsap.from('[data-enter]', {
      opacity: 0, y: 16, duration: .55, ease: 'power3.out', stagger: { amount: .2 },
      delay: .06, clearProps: 'opacity,transform',
    })
  }, { scope, dependencies: [route, reduced], revertOnUpdate: true })
}

export function useStoryMotion(scope: RefObject<HTMLElement | null>) {
  const reduced = useReducedMotion()
  useGSAP(() => {
    if (reduced) return
    const lines = gsap.utils.toArray<HTMLElement>('.hero-line > span')
    const intro = gsap.timeline({ defaults: { ease: 'power4.out' } })
    if (lines.length) intro.from(lines, { yPercent: 114, opacity: 0, duration: 1.08, stagger: .085, clearProps: 'transform,opacity' })
    intro.from('[data-hero]:not(h1)', { opacity: 0, y: 20, duration: .8, stagger: .09, clearProps: 'opacity,transform' }, lines.length ? '-=.82' : 0)
    intro.from('[data-globe]', { opacity: 0, scale: .965, duration: 1.2, clearProps: 'opacity,transform' }, '-=1.1')
    gsap.utils.toArray<HTMLElement>('[data-story]').forEach(section => {
      section.querySelectorAll('[data-reveal]').forEach(element => {
        gsap.from(element, {
          opacity: 0, y: 26, duration: .72, ease: 'power3.out', clearProps: 'opacity,transform',
          scrollTrigger: { trigger: element, start: 'top 91%', once: true },
        })
      })
    })
    const media = gsap.matchMedia()
    media.add('(min-width: 651px)', () => {
      gsap.to('[data-globe]', {
        yPercent: 8, scale: 1.02, ease: 'none',
        scrollTrigger: { trigger: '.hero', start: 'top top', end: 'bottom top', scrub: .6 },
      })
    })
    gsap.from('[data-progress]', {
      scaleY: 0, transformOrigin: 'top', ease: 'none',
      scrollTrigger: { trigger: '.agent-story', start: 'top 78%', end: 'bottom 58%', scrub: .5 },
    })
    const counters = gsap.utils.toArray<HTMLElement>('[data-count]')
    counters.forEach(element => {
      const target = Number(element.dataset.count)
      const readout = { value: 0 }
      gsap.to(readout, {
        value: target, duration: 1.05, ease: 'power2.out',
        scrollTrigger: { trigger: element, start: 'top 90%', once: true },
        onUpdate: () => { if (readout.value > 0) element.textContent = String(Math.round(readout.value)) },
        onComplete: () => { element.textContent = String(target) },
      })
    })
    return () => {
      intro.kill()
      media.revert()
      counters.forEach(element => { element.textContent = element.dataset.count ?? '' })
    }
  }, { scope, dependencies: [reduced], revertOnUpdate: true })
}
