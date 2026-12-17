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
    gsap.from('[data-enter]', {
      opacity: .25, y: 8, duration: .32, ease: 'power2.out',
      stagger: { amount: .1 }, clearProps: 'opacity,transform',
    })
  }, { scope, dependencies: [route, reduced], revertOnUpdate: true })
}

export function useStoryMotion(scope: RefObject<HTMLElement | null>) {
  const reduced = useReducedMotion()
  useGSAP(() => {
    if (reduced) return
    gsap.from('[data-hero]', {
      opacity: 0, y: 12, duration: .55, stagger: .08, ease: 'power3.out', clearProps: 'opacity,transform',
    })
    gsap.utils.toArray<HTMLElement>('[data-story]').forEach(section => {
      section.querySelectorAll('[data-reveal]').forEach(element => {
        gsap.from(element, {
          opacity: 0, y: 14, duration: .5, ease: 'power3.out', clearProps: 'opacity,transform',
          scrollTrigger: { trigger: element, start: 'top 96%', once: true },
        })
      })
    })
    const media = gsap.matchMedia()
    media.add('(min-width: 651px)', () => {
      gsap.to('[data-globe]', {
        yPercent: 4, scale: 1.01, ease: 'none',
        scrollTrigger: { trigger: '.earth-intro', start: 'top bottom', end: 'bottom top', scrub: .6 },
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
      media.revert()
      counters.forEach(element => { element.textContent = element.dataset.count ?? '' })
    }
  }, { scope, dependencies: [reduced], revertOnUpdate: true })
}
